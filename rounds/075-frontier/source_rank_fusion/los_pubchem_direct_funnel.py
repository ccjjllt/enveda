"""Attribute the E18057 PubChem witness CIDs in frozen candidate and ranking outputs."""

import argparse
import csv
import gzip
from hashlib import sha256
from inspect import getsource
import io
import json
from pathlib import Path
import re
from runpy import run_path

from los_full_fingerprint_rerank import GRADE_FILE, GRADE_ROWS, VIEWS
from los_full_formula_resolution import DigestReader, HEADER, MAX_ROW_BYTES, OUTPUT, SEAL
from los_parallel_weighted_morgan import ARMS, HEAPS, HEAP_SEAL, SLATES, SLATE_SEAL
from los_pubchem_direct_resolve import CORPUS_SHA, MAX_CID, ORDERED_CID_SHA, SOURCE_ROWS
from los_pubchem_origin_witness import RESULT as WITNESS_FILE
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-pubchem-e18057-cid-funnel"
RESULT = "los_pubchem_direct_funnel.json"
WITNESS_REF = "jiyujia/enveda-075-los-pubchem-origin-witness/1"
WITNESS_SHA = "1c13a0abf673095daff48ecf1bbeadbfad670b84af464bac6dfbeb5328f3df29"
GRADE_METRICS = ("coarse_rank", "full_top100_rank", "lots_top25_rank", "stock_head20_new5_rank")


def strict_witnesses(path, seal, wanted):
    """Verify both digests in one pass and retain only the witness records."""
    found, last, rows = {}, 0, 0
    max_cid_digits = len(str(MAX_CID))
    if path.stat().st_size != seal["compressed_bytes"]:
        raise ValueError("Strict candidate gzip size differs from the seal")
    with path.open("rb", buffering=0) as source:
        transport = DigestReader(source)
        with io.BufferedReader(transport, 1 << 20) as wire, gzip.GzipFile(fileobj=wire, mode="rb") as expanded:
            payload = DigestReader(expanded)
            with io.BufferedReader(payload, 1 << 20) as stream:
                if stream.readline(MAX_ROW_BYTES) != HEADER:
                    raise ValueError("Unexpected strict candidate TSV header")
                while line := stream.readline(MAX_ROW_BYTES):
                    cid_text, sep, tail = line.partition(b"\t")
                    if (not line.endswith(b"\n") or not sep or not cid_text.isdigit()
                            or len(cid_text) > max_cid_digits or cid_text.startswith(b"0")):
                        raise ValueError("Malformed strict CID record")
                    cid = int(cid_text)
                    if not last < cid <= MAX_CID:
                        raise ValueError("Strict PubChem candidates are out of CID order")
                    if cid in wanted:
                        formula, sep, literal = tail.removesuffix(b"\n").partition(b"\t")
                        if not sep or not formula or not literal or b"\t" in literal:
                            raise ValueError("Malformed strict witness record")
                        found[cid] = (formula.decode("ascii"), literal.decode("ascii"))
                    rows += 1
                    last = cid
    if (rows != seal["output_rows"] or transport.size != seal["compressed_bytes"]
            or transport.digest.hexdigest() != seal["sha256"]
            or payload.digest.hexdigest() != seal["raw_tsv_sha256"]):
        raise ValueError("Strict candidate bytes or row count differ from the seal")
    return found


def read_official_grade(ref, pin, witness, rank_inputs, shortlist_pin):
    path = mounted(ref.split("/")[1], GRADE_FILE)
    grader = checked(path, pin)
    csv_path = path.with_name(GRADE_ROWS)
    if (grader["status"] != "scored" or grader["cases"] != len(witness["rows"])
            or grader["shortlist_seal_sha256"] != shortlist_pin
            or grader["shortlist_input_scope"] != rank_inputs
            or grader["labels_sha256"] != witness["pins"]["labels"]
            or digest(csv_path) != grader["rows_sha256"]):
        raise ValueError("Independent grade does not match the CID witness cohort and sealed shortlist")
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    stock = {row["molecule_id"]: row["stock_rank"] for row in witness["rows"]}
    if len(rows) != len(stock) or {row["molecule_id"]: int(row["stock_rank"]) for row in rows} != stock:
        raise ValueError("Independent grade and origin witness have different archived stock ranks")
    return {row["molecule_id"]: {
        arm: {view: {metric: int(row[f"{arm}__{view}__{metric}"]) for metric in GRADE_METRICS}
              for view in VIEWS} for arm in ARMS} for row in rows}


def diagnose(out, pins):
    witness = checked(mounted(WITNESS_REF.split("/")[1], WITNESS_FILE), WITNESS_SHA)
    published = witness["sources"]["CID-SMILES.gz"]
    if (witness["status"] != "audited" or published["compressed_sha256"] != CORPUS_SHA
            or published["rows"] != SOURCE_ROWS or published["last_cid"] != MAX_CID
            or published["ordered_cid_sha256"] != ORDERED_CID_SHA
            or published["gzip_eof_verified"] is not True or published["strict_cid_order"] is not True):
        raise ValueError("Origin witness does not bind the fixed PubChem CID-SMILES snapshot")
    witness_rows = witness["rows"]
    roster = {row["molecule_id"] for row in witness_rows}
    misses = {row["molecule_id"]: set(row["pubchem_cids"]) for row in witness_rows
              if not row["stock_rank"] and row["pubchem_cids"]}
    if (len(witness_rows) != len(roster) or len(roster) != 57 or len(misses) != 51
            or any(type(cid) is not int or not 1 <= cid <= MAX_CID for cids in misses.values() for cid in cids)):
        raise ValueError("Unexpected frozen witnessed stock-miss cohort")

    strict_path = mounted(pins["strict_ref"].split("/")[1], SEAL)
    strict = checked(strict_path, pins["strict_seal"])
    if (strict["status"] != "resolved" or strict["corpus_sha256"] != CORPUS_SHA
            or strict["input"]["source_id"] != "CID" or strict["path"] != OUTPUT
            or not strict["output_complete"] or not strict["covers_entire_capture_shard"]
            or not strict["physical_capture_verified"] or strict["official_rdkit"] != "2026.03.3"):
        raise ValueError("Require the complete strict PubChem resolution with original CID ordinals")

    rank_slug = pins["rank_ref"].split("/")[1]
    shortlist_path = mounted(rank_slug, SLATE_SEAL)
    shortlist = checked(shortlist_path, pins["shortlist_seal"])
    rank_inputs = shortlist["inputs"]
    if (shortlist["status"] != "sealed" or shortlist["cases"] != len(roster)
            or shortlist["clocks"]["source_files"] != 1 or shortlist["rdkit"] != strict["official_rdkit"]
            or rank_inputs["candidate_ref"] != pins["strict_ref"] or rank_inputs["candidate_file"] != strict["path"]
            or rank_inputs["candidate_sha256"] != strict["sha256"]
            or rank_inputs["proposal"] != strict["input"]["proposal_seal_sha256"]):
        raise ValueError("The rank-full shortlist did not use the same strict candidate source and formula proposals")

    heap_path = shortlist_path.with_name(HEAP_SEAL)
    heap_seal = json.loads(heap_path.read_bytes())
    heap_pin = shortlist["clocks"]["formula_heaps_sha256"]
    if (heap_seal["status"] != "formula_heaps_sealed" or heap_seal["interval"] != [1, None]
            or heap_seal["cases"] != len(roster) or heap_seal["inputs"] != rank_inputs
            or heap_seal["source_rows"] != strict["output_rows"] or heap_seal["range_rows"] != strict["output_rows"]
            or heap_seal["cache_array_sha256"] != shortlist["cache_array_sha256"] or heap_seal["heaps_sha256"] != heap_pin):
        raise ValueError("The full-source formula heap does not bind the shortlist and strict candidate rows")

    strict_hits = strict_witnesses(strict_path.with_name(OUTPUT), strict, set().union(*misses.values()))
    heaps = checked(heap_path.with_name(HEAPS), heap_pin)
    if heaps.keys() != roster:
        raise ValueError("Formula heaps differ from the frozen witness roster")
    records = {}
    for case, cids in sorted(misses.items()):
        in_heap = []
        for formula, candidates in sorted(heaps[case].items()):
            for position, (_, negative_cid, literal) in enumerate(candidates, 1):
                cid = -negative_cid
                if cid in cids:
                    if strict_hits.get(cid) != (formula, literal):
                        raise ValueError("An exact CID in the formula heap differs from its strict record")
                    in_heap.append(dict(cid=cid, formula=formula, formula_heap_rank=position))
        records[case] = dict(molecule_id=case, witnessed_cids=sorted(cids),
                             strict_cids=sorted(cids.intersection(strict_hits)), formula_heap_hits=in_heap)
    del heaps

    slates = checked(shortlist_path.with_name(SLATES), shortlist["shortlist_sha256"])
    if slates.keys() != roster or any(row.keys() != set(ARMS) for row in slates.values()):
        raise ValueError("Shortlist differs from the frozen witness roster or allocation arms")
    for case, row in records.items():
        heap_cids = {hit["cid"] for hit in row["formula_heap_hits"]}
        witnessed_cids = misses[case]
        row["shortlist_hits"] = {}
        for arm in ARMS:
            hits = []
            for position, candidate in enumerate(slates[case][arm], 1):
                cid = candidate["source_ordinal"]
                if cid in witnessed_cids:
                    if cid not in heap_cids or strict_hits.get(cid) != (candidate["formula"], candidate["smiles"]):
                        raise ValueError("A shortlisted exact CID did not survive the matching formula heap")
                    hits.append(dict(cid=cid, shortlist_rank=position))
            row["shortlist_hits"][arm] = hits
    del slates

    rows = list(records.values())
    summary = dict(cases=len(rows), strict_hit_cases=sum(bool(row["strict_cids"]) for row in rows),
                   formula_heap_hit_cases=sum(bool(row["formula_heap_hits"]) for row in rows),
                   shortlist_hit_cases={arm: sum(bool(row["shortlist_hits"][arm]) for row in rows) for arm in ARMS})
    if pins.get("grade_ref"):
        grades = read_official_grade(pins["grade_ref"], pins["grade_seal"], witness, rank_inputs, pins["shortlist_seal"])
        for case, row in records.items():
            row["official_identity_ranks"] = grades[case]
        summary["official_identity_rank_hits"] = {
            arm: {view: {metric: sum(row["official_identity_ranks"][arm][view][metric] > 0 for row in rows)
                         for metric in GRADE_METRICS} for view in VIEWS} for arm in ARMS}

    result = dict(status="diagnosed", source_id="CID", corpus_sha256=CORPUS_SHA, inputs=pins,
                  witness_ref=WITNESS_REF, witness_sha256=WITNESS_SHA, formula_heaps_sha256=heap_pin,
                  shortlist_sha256=shortlist["shortlist_sha256"], summary=summary, rows=rows,
                  scope="Retrospective diagnosis of known exact PubChem CIDs in 51 witnessed stock misses. "
                        "CID absence is a lower-bound observation because another CID may match the same identity. "
                        "Optional official identity ranks are read from the independent grade. No new ranking is computed.")
    emit(out / RESULT, result)
    print(json.dumps(summary), flush=True)


def build(out, strict_ref, strict_seal, rank_ref, shortlist_seal, grade_ref=None, grade_seal=None):
    pins = dict(strict_ref=strict_ref, strict_seal=strict_seal, rank_ref=rank_ref, shortlist_seal=shortlist_seal)
    refs = [(strict_ref, strict_seal, r"enveda-075-pubchem-e18057-(?:direct|offline)-resolve"),
            (rank_ref, shortlist_seal, r"enveda-075-los-morgan-parallel-full-[0-9a-f]{12}")]
    if grade_ref or grade_seal:
        refs.append((grade_ref, grade_seal, r"enveda-075-pubchem-e18057-full-fingerprint-score"))
        pins.update(grade_ref=grade_ref, grade_seal=grade_seal)
    if any(not re.fullmatch(rf"{OWNER}/{slug}/[1-9][0-9]*", ref or "")
           or not re.fullmatch(r"[0-9a-f]{64}", pin or "") for ref, pin, slug in refs):
        raise ValueError("Provide exact strict and rank-full versions with their seal SHA-256, plus a paired optional grade")
    mounts = [WITNESS_REF, *(ref for ref, _, _ in refs)]
    settings = ("WITNESS_REF", "WITNESS_SHA", "WITNESS_FILE", "RESULT", "CORPUS_SHA", "MAX_CID", "ORDERED_CID_SHA",
                "SOURCE_ROWS", "HEAPS", "HEAP_SEAL", "SLATES", "SLATE_SEAL", "GRADE_FILE", "GRADE_ROWS", "VIEWS",
                "GRADE_METRICS", "ARMS", "HEADER", "MAX_ROW_BYTES", "OUTPUT", "SEAL")
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "digest", "emit", "mounted"))
    code = "\n\n".join((
        "import csv,gzip,io,json\nfrom hashlib import sha256\nfrom pathlib import Path",
        "\n".join(f"{key}={globals()[key]!r}" for key in settings), helpers,
        *(getsource(method) for method in (DigestReader, strict_witnesses, read_official_grade, diagnose)),
        f"diagnose(Path('/kaggle/working'),{pins!r})",
    ))
    compile(code, SLUG, "exec")
    image = run_path(str(HERE.parent / "virtual_np/build.py"))["IMAGE"]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=image,
                    dataset_sources=[], competition_sources=[], kernel_sources=mounts)
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts, result=RESULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("strict-ref", "strict-seal", "rank-ref", "shortlist-seal"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--grade-ref")
    parser.add_argument("--grade-seal")
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
