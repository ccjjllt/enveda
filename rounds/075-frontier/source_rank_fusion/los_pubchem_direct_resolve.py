"""Package strict offline resolution of frozen PubChem candidate captures."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent

import los_full_formula_resolution as strict


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
CAPTURE_SLUG = "enveda-075-pubchem-e18057-direct-capture"
OFFLINE_CAPTURE_SLUG = "enveda-075-pubchem-e18057-offline-capture"
NP60_CAPTURE_SLUG = "enveda-075-np60-pubchem-capture"
NP60_PROPOSAL_SLUG = "enveda-075-np60-pubchem-proposals"
SLUG = "enveda-075-pubchem-e18057-direct-resolve"
FILE = "CID-SMILES.gz"
CORPUS_SHA = "e55738f8730035e824d46e627ba987ea4f7d43fdaf8ed40eacadd4142244205a"
ORDERED_CID_SHA = "164209eaf7e053ed3ceded1593a877f202f33f23ef84aa4479323b8490455a81"
SOURCE_ROWS = 125_069_300
MAX_CID = 179_457_766
COMPRESSED_BYTES = 1_491_082_107
DECODED_BYTES = 8_895_979_477
SNAPSHOT = dict(revision="2026-11-28T13:56:38Z", catalog="PubChem Compound", file=FILE,
                expected_rows=SOURCE_ROWS, expected_sha256=CORPUS_SHA, max_cid=MAX_CID, source_id="CID")


def capture_geometry(seal, pins, expected):
    fields = ("proposal_seal_sha256", "proposal_sha256", "assignment_sha256", "shard_index", "shard_count")
    if (seal["status"] != "capture_sealed" or seal["catalog_verified"] is not True
            or seal["output_complete"] is not True or any(seal[k] != pins[k] for k in fields)
            or seal["formulas"] != expected["formulas"] or seal["shard_formula_count"] != len(expected["formulas"])
            or seal["rows"] != SOURCE_ROWS or seal["decoded_bytes"] != DECODED_BYTES
            or seal["compressed_bytes"] != COMPRESSED_BYTES or seal["corpus_sha256"] != CORPUS_SHA
            or seal["source_parts_verified"] != [FILE] or seal["frozen_source"] != SNAPSHOT):
        raise ValueError("Capture does not match the fixed PubChem bytes or blind proposal assignment")
    source = seal["source"]
    if (source["url"] != f"https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/{FILE}"
            or source["compressed_bytes"] != COMPRESSED_BYTES or source["compressed_sha256"] != CORPUS_SHA
            or source["gzip_eof_verified"] is not True or source["strict_cid_order"] is not True
            or (source["first_cid"], source["last_cid"]) != (1, CORPUS_ROWS)
            or source["expected_ordered_cid_sha256"] != ORDERED_CID_SHA):
        raise ValueError("PubChem transport verification or CID geometry differs from the fixed snapshot")
    lanes = seal["lanes"]
    if lanes.keys() != {"native", "pending"}:
        raise ValueError("Capture must contain both complete formula lanes")
    for lane, filename, counts in (("native", NATIVE, "native_target_rows"), ("pending", PENDING, "pending_rows")):
        item = lanes[lane]
        if (item["path"] != filename or item["status"] != "finished" or item["rows"] != seal[counts]
                or type(item["rows"]) is not int or not 0 <= item["rows"] <= SOURCE_ROWS
                or type(item["bytes"]) is not int or item["bytes"] <= 0
                or any(not re.fullmatch(r"[0-9a-f]{64}", item[key]) for key in ("sha256", "raw_tsv_sha256"))):
            raise ValueError(f"Invalid PubChem capture manifest for {lane}")
    hist = seal["native_formula_matches"]
    if (hist.keys() != set(expected["formulas"]) or any(type(n) is not int or n < 0 for n in hist.values())
            or sum(hist.values()) != lanes["native"]["rows"] or sum(x["rows"] for x in lanes.values()) > SOURCE_ROWS):
        raise ValueError("Captured PubChem formula histogram does not account for the two lanes")


def resolve_np60(out, pins, workers, output_cap):
    proposal_ref = pins["proposal_ref"]
    path = mounted(proposal_ref.split("/")[1], "los_blind_heavy_proposals_seal.json")
    proposal = checked(path, pins["proposal_seal_sha256"])
    payload = checked(path.with_name("los_blind_heavy_proposals.json"), proposal["proposal_sha256"])
    arms = ["catalog_top5", "c34_mass_top5"]
    formulas = sorted(payload["formula_to_heavy"])
    if (proposal["status"] != "sealed" or proposal["cohort"] != "np60" or proposal["cases"] != 60
            or proposal["spectra"] != 98 or proposal["arms"] != arms or len(payload["per_query"]) != 60
            or proposal["distinct_formulas"] != len(formulas) or not formulas
            or any(set(row) != set(arms) or any(len(values) > 5 or len(set(values)) != len(values)
                   for values in row.values()) for row in payload["per_query"].values())
            or set(formulas) != {f for row in payload["per_query"].values() for values in row.values() for f in values}):
        raise ValueError("The independent NP60 proposals do not bind the two complete blind arms")
    capture_path = mounted(pins["capture_ref"].split("/")[1], CAPTURE_SEAL)
    capture = checked(capture_path, pins["capture_seal_sha256"])
    if capture["cohort"] != "np60" or capture["proposal_ref"] != proposal_ref:
        raise ValueError("The NP60 capture does not refer to the independently mounted proposals")
    assignment = sha256(json.dumps([formulas], separators=(",", ":")).encode()).hexdigest()
    verified = dict(pins, proposal_sha256=proposal["proposal_sha256"], assignment_sha256=assignment)
    resolve(out, verified, {"formulas": formulas}, workers, 0, 1, output_cap)


def e180_assignment():
    refs = strict.ROOT / "data/references"
    proposal = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    replay = json.loads((refs / "075-e180-los-exact-formula-th-prefix-2026-11-28.json").read_bytes())
    proposal_pin = proposal["proposal_seal_sha256"]
    measured = replay["result"]
    formulas = sorted(measured["native_formula_matches"])
    if (proposal["proposal_status"] != "COMPLETE" or replay["status"] != "MEASURED"
            or measured["proposal_seal_sha256"] != proposal_pin
            or len(formulas) != proposal["proposal_seal"]["distinct_formulas"] or len(formulas) != 334):
        raise ValueError("Require the complete frozen blind formula assignment")
    return proposal_pin, proposal["proposal_seal"]["proposal_sha256"], formulas


def build(out, capture_ref, capture_seal, workers=3, output_cap=strict.OUTPUT_CAP, proposal_ref=None, proposal_seal=None):
    from real_trace_build import functions

    capture = re.fullmatch(rf"{OWNER}/({CAPTURE_SLUG}|{OFFLINE_CAPTURE_SLUG}|{NP60_CAPTURE_SLUG})/[1-9][0-9]*", capture_ref or "")
    if (not capture or not re.fullmatch(r"[0-9a-f]{64}", capture_seal or "")
            or not 1 <= workers <= 3 or not 0 < output_cap <= strict.OUTPUT_CAP):
        raise ValueError("Expected an exact PubChem capture version, valid seal SHA-256 and resource bounds")
    pins = dict(capture_ref=capture_ref, capture_seal_sha256=capture_seal, catalog=SNAPSHOT["catalog"], source_id="CID")
    kernel_sources = [capture_ref]
    is_np60 = capture.group(1) == NP60_CAPTURE_SLUG
    if is_np60:
        if (not re.fullmatch(rf"{OWNER}/{NP60_PROPOSAL_SLUG}/[1-9][0-9]*", proposal_ref or "")
                or not re.fullmatch(r"[0-9a-f]{64}", proposal_seal or "")):
            raise ValueError("The NP60 capture requires its exact independently sealed proposal version")
        pins.update(proposal_ref=proposal_ref, proposal_seal_sha256=proposal_seal, shard_count=1, shard_index=0,
                    cohort="np60")
        kernel_sources.append(proposal_ref)
        entry = f"resolve_np60(out,{pins!r},{workers},{output_cap})"
        slug = "enveda-075-np60-pubchem-resolve"
    else:
        if proposal_ref is not None or proposal_seal is not None:
            raise ValueError("The E18057 capture uses its original frozen proposals")
        proposal_pin, proposal_payload, formulas = e180_assignment()
        assignment = sha256(json.dumps([formulas], separators=(",", ":")).encode()).hexdigest()
        pins.update(proposal_seal_sha256=proposal_pin, proposal_sha256=proposal_payload,
                    shard_count=1, shard_index=0, assignment_sha256=assignment)
        expected = dict(formulas=formulas)
        entry = f"resolve(out,{pins!r},{expected!r},{workers},0,1,{output_cap})"
        slug = SLUG if capture.group(1) == CAPTURE_SLUG else "enveda-075-pubchem-e18057-offline-resolve"
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("CAPTURE_SEAL", "NATIVE", "PENDING", "OUTPUT", "SEAL", "WORKING_RESERVE", "HEADER", "PENDING_HEADER",
             "BUFFER_BYTES", "MAX_ROW_BYTES", "BATCH", "BATCH_LITERAL_BYTES", "POLICY")
    constants = {name: getattr(strict, name) for name in names}
    # The shared lane reader bounds the source ordinal, which is the CID for this capture.
    constants.update(CORPUS_ROWS=MAX_CID, CORPUS_SHA=CORPUS_SHA, SOURCE_ROWS=SOURCE_ROWS, SNAPSHOT=SNAPSHOT,
                     FILE=FILE, COMPRESSED_BYTES=COMPRESSED_BYTES, DECODED_BYTES=DECODED_BYTES,
                     ORDERED_CID_SHA=ORDERED_CID_SHA)
    definitions = "\n".join(f"{name}={value!r}" for name, value in constants.items())
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    methods = (strict.OutputLimit, strict.LimitedBytes, strict.DigestReader, capture_geometry, strict.lane_rows,
               strict.selected_rows, strict.init_worker, strict.reference_formula, strict.bounded_batches,
               strict.resolve_batch, strict.resolve)
    if is_np60:
        methods = (*methods, resolve_np60)
    code = "\n\n".join((
        "import io,json,os,re,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input');out=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        definitions, helpers, *(getsource(method) for method in methods),
        f"if __name__ == '__main__':\n{indent(common['METRIC_BOOTSTRAP'].strip(), '    ')}\n"
        f"    {entry}\n",
    ))
    compile(code, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=kernel_sources, dataset_sources=[common["WHEEL"]], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), capture_ref=capture_ref,
                source_id="CID", corpus_sha256=CORPUS_SHA, candidate_file=strict.OUTPUT, seal_file=strict.SEAL)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--capture-ref", required=True)
    cli.add_argument("--capture-seal", required=True)
    cli.add_argument("--proposal-ref")
    cli.add_argument("--proposal-seal")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--output-cap", type=int, default=strict.OUTPUT_CAP)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
