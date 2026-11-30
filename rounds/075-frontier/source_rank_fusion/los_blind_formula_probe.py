"""Measure a label-free, bounded LOTS heavy-composition prefix scan."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import dedent

from los_prefix_probe import CORPUS_ROWS, CORPUS_SHA, FIRST, OWNER, REPOSITORY, REVISION


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-blind-formula"
PROPOSAL_SLUG = SLUG + "-proposals"
FORMULA_FILE = "e180_catalog_formula_predictions.json"
FIDDLE_FILE = "e180_fiddle_confidence_predictions.json"
PROPOSAL_FILE = "los_blind_heavy_proposals.json"
PROPOSAL_SEAL = "los_blind_heavy_proposals_seal.json"
CASES = 57
SPECTRA = 201
PREFIX_BYTES = 256 * 2**20
PILOT_SIZES = (256, 1024)
E180_PINS = {
    "formula_seal": "316b9c2f6c7af3c47d71afef31bfee9586f9cda2dcb92f1434a37224374ee18e",
    "fiddle_seal": "277ada794d2968a4018e6443f9061e4850d8f665ed2fe3c9fa11a8ccfe3a1c85",
    "query_manifest": "6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950",
    "koushik_seal": "0f86122dec37ab6778d9f71f25107876cc11a1b7a59e7b95cf2e077f16bb0d26",
    "c34_lists": "365b28ec7bf3705f942fc412a4036b6f742eb9153bed1ad97feffa691ccd0e12",
}
ARMS = ("catalog_top5", "fiddle_top5", "shifted_fiddle_top5", "c34_mass_top5")
PREFIX_POLICY = (
    "Bounded prefix of the author's byte-sorted single Zstandard stream. The corpus prefix is not a coverage sample. "
    "Count full heavy-element compositions for conventional canonical OpenSMILES tokens; implicit and explicit H "
    "are intentionally unconstrained. Isotopic heavy atoms count by their element. Charge, isotopic mass, graph "
    "validity, fragments and complete molecular formula require downstream validation. Exclusion buckets identify the "
    "first detected reason while scanning a line. No reference structures, spectra, labels or accessions are mounted."
)


def heavy(formula):
    import re

    pieces = re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)?", formula)
    if not pieces or "".join(element + count for element, count in pieces) != formula:
        raise ValueError("Invalid predicted formula")
    elements = {element: count for element, count in pieces}
    if len(elements) != len(pieces):
        raise ValueError("Repeated element in a predicted formula")
    elements.pop("H", None)
    if not elements:
        raise ValueError("No heavy composition in a predicted formula")
    return "".join(element + (elements[element] if elements[element] != "1" else "") for element in sorted(elements))


def proposal(out, versions, pins):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected C34 formula runtime")
    fp = mounted(versions["formula"].split("/")[1], "e180_catalog_formula_seal.json")
    fs = checked(fp, pins["formula_seal"])
    ranking = checked(fp.with_name(FORMULA_FILE), fs["predictions_sha256"])
    ap = mounted(versions["fiddle"].split("/")[1], "e180_fiddle_confidence_seal.json")
    a = checked(ap, pins["fiddle_seal"])
    confidence = checked(ap.with_name(FIDDLE_FILE), a["data_sha256"])
    kp = mounted(versions["koushik"].split("/")[1], "e180_confirm_seal.json")
    k = checked(kp, pins["koushik_seal"])
    c34 = checked(kp.with_name("pc_lists.json"), pins["c34_lists"])
    if ((fs["cases"], fs["scans"], len(ranking), len(confidence["scans"]), k["molecules"])
            != (CASES, SPECTRA, CASES, SPECTRA, CASES)
            or any(d["status"] != "sealed" for d in (fs, a, k))
            or fs["query_manifest_sha256"] != pins["query_manifest"]
            or a["query_manifest_sha256"] != pins["query_manifest"]
            or a["formula_seal_sha256"] != pins["formula_seal"]
            or k["blind_manifest_sha256"] != pins["query_manifest"]
            or ranking.keys() != c34.keys()):
        raise ValueError("Unbound archived anonymous predictions")
    modes = confidence["modes"]
    if set(modes) != {"observed", "shifted"} or any(m["cases"].keys() != ranking.keys() for m in modes.values()):
        raise ValueError("The native FIDDLE cases differ from the frozen measured precursor cohort")
    queries, counters = {}, {"c34_invalid_or_charged": 0, "c34_outside_frozen_mass": 0}
    for q, entry in sorted(ranking.items()):
        mass, catalog = (entry["ranking"][name] for name in ("mass", "catalog"))
        if len(mass) != len(set(mass)) or len(catalog) != len(set(catalog)) or set(mass) != set(catalog):
            raise ValueError("Candidate rosters do not have the same frozen formulas")
        eligible = set(mass)
        arms = {"catalog_top5": catalog[:5]}
        for mode, arm in (("observed", "fiddle_top5"), ("shifted", "shifted_fiddle_top5")):
            r = modes[mode]["cases"][q]
            support = r["spectral"]
            if (r["mass_roster"] != mass or r["catalog"] != (catalog[0] if catalog else None)
                    or bool(support) != bool(r["support_class"])
                    or (support and support not in eligible)):
                raise ValueError("Replicate FIDDLE does not bind the original mass proposals")
            arms[arm] = list(dict.fromkeys(([support] if support else []) + catalog))[:5]
        c34_order = []
        for literal in c34[q]["pc"]:
            m = Chem.MolFromSmiles(literal)
            if m is None or Chem.GetFormalCharge(m) or len(Chem.GetMolFrags(m)) != 1:
                counters["c34_invalid_or_charged"] += 1
                continue
            formula = hill(CalcMolFormula(m))
            if formula not in eligible:
                counters["c34_outside_frozen_mass"] += 1
                continue
            if formula not in c34_order:
                c34_order.append(formula)
        arms["c34_mass_top5"] = c34_order[:5]
        queries[q] = arms
    signatures = {f: heavy(f) for arms in queries.values() for slate in arms.values() for f in slate}
    if not signatures or any(set(row) != set(ARMS) for row in queries.values()):
        raise ValueError("No complete heavy-composition proposals")
    proposal_sha = emit(out / PROPOSAL_FILE, dict(per_query=queries, formula_to_heavy=signatures))
    emit(out / PROPOSAL_SEAL, dict(status="sealed", cases=CASES, spectra=SPECTRA, inputs=pins, sources=versions,
         proposal_sha256=proposal_sha, counters=counters, distinct_formulas=len(signatures),
         distinct_heavy_compositions=len(set(signatures.values())),
         policy="All arms propose at most five neutral formulas. FIDDLE can prepend the observed replicate-supported leader and its shifted control repeats the same rule. C34 contributes distinct predicted formulas also in the complete measured-mass roster. Project exact formulas to full heavy-element count only; keep arms separate."))


def send_prefix(client, sink, errors, limit):
    import time

    import requests

    part = PARTS[FIRST]
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{FIRST}?download=true"
    compressed, old_prefix = sha256(), sha256()
    position, redirects = 0, set()
    for attempt in range(8):
        try:
            expected = f"bytes {position}-{limit-1}/{part['bytes']}"
            headers = {"Range": f"bytes={position}-{limit-1}", "Accept-Encoding": "identity"}
            with client.get(url, stream=True, headers=headers, timeout=(30, 120)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Publisher did not return the exact requested prefix range")
                for step in response.history:
                    if pointer := step.headers.get("X-Linked-ETag"):
                        identity = pointer.strip('"')
                        if identity != part["sha256"]:
                            raise ValueError("Redirected asset differs from the pinned LFS pointer")
                        redirects.add(identity)
                for block in response.iter_content(2**20):
                    if len(block) > limit - position:
                        raise ValueError("Publisher exceeded the frozen prefix budget")
                    sink.write(block)
                    compressed.update(block)
                    if position < PREFIX_BYTES:
                        old_prefix.update(block[:PREFIX_BYTES-position])
                    position += len(block)
            if position == limit:
                break
        except requests.RequestException:
            if position == limit:
                break
            if attempt == 7:
                raise RuntimeError(f"Unable to resume the public prefix from byte {position}") from None
        except BrokenPipeError:
            errors.seek(0)
            raise RuntimeError("Decoder pipe closed: " + errors.read().decode(errors="replace")[-600:]) from None
        time.sleep(min(5 + attempt * 3, 25))
    if position != limit or old_prefix.hexdigest() != EXPECTED_PREFIX["compressed_prefix_sha256"]:
        raise ValueError("Prefix did not reproduce the authenticated first 256 MiB")
    return compressed.hexdigest(), sorted(redirects)


def probe(tmp, out, proposal_pin, limit):
    import csv
    import re
    import resource
    import shutil
    import subprocess
    import sys
    import time

    import requests

    source = mounted(PROPOSAL_SLUG, PROPOSAL_SEAL)
    seal = checked(source, proposal_pin)
    data = checked(source.with_name(PROPOSAL_FILE), seal["proposal_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["spectra"] != SPECTRA
            or seal["inputs"] != E180_PINS or len(data["per_query"]) != CASES
            or any(set(r) != set(ARMS) or any(len(a) > 5 for a in r.values()) for r in data["per_query"].values())):
        raise ValueError("The label-free formula proposals changed")
    formulas = {f for r in data["per_query"].values() for a in r.values() for f in a}
    if {f: heavy(f) for f in formulas} != data["formula_to_heavy"]:
        raise ValueError("The heavy composition is not a projection of the sealed formulas")
    signatures = sorted(set(data["formula_to_heavy"].values()))
    if len(signatures) != seal["distinct_heavy_compositions"] or len(formulas) != seal["distinct_formulas"]:
        raise ValueError("Proposal count differs")
    target = tmp / "heavy_compositions.txt"
    target.write_text("\n".join(signatures) + "\n", encoding="ascii")
    binary = tmp / "los_blind_formula_scan"
    subprocess.run(["c++", "-O3", "-std=c++17", str(tmp / "los_blind_formula_scan.cpp"), "-o", str(binary)],
                   check=True, timeout=180)
    if shutil.which("zstd"):
        decoder = ["zstd", "-d", "-c", "--long=31"]
        implementation = subprocess.run(["zstd", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    else:
        import zstandard

        decoder = [sys.executable, "-c", "import shutil,sys,zstandard; "
                   "r=zstandard.ZstdDecompressor(max_window_size=2147483648).stream_reader(sys.stdin.buffer); "
                   "shutil.copyfileobj(r,sys.stdout.buffer,1024*1024)"]
        implementation = f"python-zstandard {zstandard.__version__}"
    started = time.monotonic()
    samples = out / "los_blind_formula_diagnostic_samples.tsv"
    with (tmp / "decoder.stderr").open("wb+") as errors, requests.Session() as client:
        with subprocess.Popen(decoder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors) as decompress:
            with subprocess.Popen([str(binary), str(target), str(samples)], stdin=decompress.stdout,
                                  stdout=subprocess.PIPE, text=True) as scan:
                decompress.stdout.close()
                try:
                    compressed_pin, redirects = send_prefix(client, decompress.stdin, errors, limit)
                finally:
                    decompress.stdin.close()
                output = scan.communicate(timeout=1_200)[0].splitlines()
                decoder_status = decompress.wait(timeout=1_200)
                errors.seek(0)
                diagnostic = errors.read().decode(errors="replace").strip()
                if (scan.returncode or not output
                        or decoder_status and not re.search(r"premature end|unexpected end|incomplete", diagnostic, re.I)):
                    raise RuntimeError("Bounded Zstandard decoding or lexical screening failed: " + diagnostic[-600:])
    elapsed = time.monotonic() - started
    native = output[-1].split("\t")
    if native[0] != "stream" or len(native) != 10:
        raise ValueError("Unexpected native probe summary")
    decoded, partial, matched, collisions, within_elements, foreign, wildcard, unsupported, empty = map(int, native[1:])
    counts = {}
    for row in output[:-1]:
        kind, signature, count = row.split("\t")
        if kind != "target" or signature in counts:
            raise ValueError("Unexpected native composition histogram")
        counts[signature] = int(count)
    rows = within_elements + foreign + wildcard + unsupported + empty
    baseline_lines = EXPECTED_PREFIX["complete_smiles_lines"]
    baseline_bytes = EXPECTED_PREFIX["decoded_bytes"]
    if (counts.keys() != set(signatures) or sum(counts.values()) != matched or matched > within_elements
            or (limit == PREFIX_BYTES and (rows, decoded) != (baseline_lines, baseline_bytes))
            or (limit > PREFIX_BYTES and (rows <= baseline_lines or decoded <= baseline_bytes))):
        raise ValueError("Native histogram does not reproduce the verified prefix geometry")
    positions = data["formula_to_heavy"]
    arm_sizes = {arm: {q: sum(counts[k] for k in {positions[f] for f in arms[arm]})
                       for q, arms in data["per_query"].items()} for arm in ARMS}
    histograms = {}
    for arm, sizes in arm_sizes.items():
        keys = {positions[f] for r in data["per_query"].values() for f in r[arm]}
        ns = sorted(sizes.values())
        histograms[arm] = dict(unique_heavy_compositions=len(keys), unique_corpus_rows=sum(counts[k] for k in keys),
                               query_row_pairs=sum(ns), queries_with_rows=sum(n > 0 for n in ns),
                               min_per_query=ns[0], median_per_query=ns[len(ns)//2], max_per_query=ns[-1])
    with samples.open(newline="", encoding="ascii") as stream:
        sample_rows = list(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    if len(sample_rows) > 76 or any(len(r) != 3 or len(r[2]) > 512 for r in sample_rows):
        raise ValueError("The lexical diagnostic exceeded its fixed sample budget")
    result = dict(status="measured_prefix", cases=CASES, proposal_seal_sha256=proposal_pin,
                  proposal_sha256=seal["proposal_sha256"], source=REPOSITORY, revision=REVISION,
                  corpus_sha256=CORPUS_SHA, corpus_rows=CORPUS_ROWS, dataset_doi="10.5281/zenodo.20799971",
                  first_part=FIRST, part_lfs_sha256=PARTS[FIRST]["sha256"], publisher_redirect_sha256=redirects,
                  compressed_prefix_bytes=limit, compressed_prefix_sha256=compressed_pin, decoded_bytes=decoded,
                  complete_smiles_lines=rows, trailing_partial_bytes=partial, elapsed_seconds=elapsed,
                  compressed_mib_per_second=limit / elapsed / 2**20, decoded_mib_per_second=decoded / elapsed / 2**20,
                  rows_per_second=rows / elapsed, decoder=implementation, decoder_exit=decoder_status,
                  decoder_note=diagnostic[-500:], subprocess_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  exact_heavy_match_rows=matched, hash_routed_nonmatches=collisions, distribution=counts,
                  per_arm=histograms, per_query_arm_sizes=arm_sizes,
                  row_accounting=dict(lexed_within_elements=within_elements, foreign_element=foreign, wildcard=wildcard,
                                      unsupported=unsupported, no_heavy_atoms=empty),
                  diagnostic_samples=len(sample_rows), diagnostic_samples_sha256=digest(samples),
                  scanner_sha256=digest(tmp / "los_blind_formula_scan.cpp"), scope=PREFIX_POLICY, attribution=ATTRIBUTION)
    emit(out / "los_blind_formula_prefix_result.json", result)
    print(json.dumps({k: result[k] for k in ("status", "compressed_prefix_bytes", "decoded_bytes", "complete_smiles_lines",
                                            "elapsed_seconds", "exact_heavy_match_rows", "row_accounting", "per_arm")}), flush=True)


def build(args):
    import sys

    sys.path.insert(0, str(HERE))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    refs = ROOT / "data/references"

    def receipt(name):
        return json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())

    source = receipt("e180-open-structure-catalogs")["lots_of_smiles"]
    parts = {r["file"]: {"bytes": r["bytes"], "sha256": r["sha256"]} for r in source["parts"]}
    previous = receipt("los-stream-prefix")
    last = previous["result"]
    if ((source["mirror_revision"], source["compressed_sha256"], source["rows"], source["license"])
            != (REVISION, CORPUS_SHA, CORPUS_ROWS, "CC BY 4.0")
            or parts.keys() != {f"corpus.canonical.smi.zst.part-a{c}" for c in "abcdefghi"}
            or sum(p["bytes"] for p in parts.values()) != source["bytes"]
            or (last["revision"], last["first_part"], last["compressed_prefix_bytes"], last["parts"])
            != (REVISION, FIRST, PREFIX_BYTES, parts) or previous["probe_status"] != "COMPLETE"):
        raise ValueError("The fixed publisher release/frame-prefix probes differ")
    const = dict(REPOSITORY=REPOSITORY, REVISION=REVISION, FIRST=FIRST, CORPUS_SHA=CORPUS_SHA, CORPUS_ROWS=CORPUS_ROWS,
                 PARTS=parts, ATTRIBUTION=source["attribution"], PREFIX_BYTES=PREFIX_BYTES, PREFIX_POLICY=PREFIX_POLICY,
                 EXPECTED_PREFIX={k: last[k] for k in ("compressed_prefix_sha256", "complete_smiles_lines", "decoded_bytes")},
                 E180_PINS=E180_PINS, ARMS=ARMS, CASES=CASES, SPECTRA=SPECTRA, PROPOSAL_SLUG=PROPOSAL_SLUG,
                 PROPOSAL_FILE=PROPOSAL_FILE, PROPOSAL_SEAL=PROPOSAL_SEAL, FORMULA_FILE=FORMULA_FILE, FIDDLE_FILE=FIDDLE_FILE)
    helper = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "digest", "emit", "mounted"])
    files = {}
    if args.stage == "proposals":
        formula = receipt("e18057-catalog-formula")
        fiddle = receipt("e18057-catalog-fiddle-confidence")
        koushik = receipt("0511-e18057-confirmation")
        c34_pin = receipt("e18057-real-stage-replay")["result"]["blind"]
        if ((formula["seal_sha256"], fiddle["seal_sha256"], koushik["blind_manifest_sha256"], koushik["gpu"]["seal_sha256"],
             c34_pin["source_files"]["pc_lists.json"]) != tuple(E180_PINS.values())
                or formula["prediction_status"] != "COMPLETE" or fiddle["prediction_status"] != "COMPLETE"
                or koushik["gpu"]["status"] != "COMPLETE" or c34_pin["gpu_sha256"] != E180_PINS["koushik_seal"]):
            raise ValueError("Need the completed, bound E18057 FIDDLE and C34 outputs")
        versions = dict(formula=formula["prediction"], fiddle=fiddle["prediction"], koushik=koushik["gpu"]["ref"])
        slug, deps, wheels = PROPOSAL_SLUG, list(versions.values()), [common["WHEEL"]]
        helper += "\n\n" + functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["hill"])
        methods = (heavy, proposal)
        call, bootstrap = f"proposal(out,{versions!r},E180_PINS)", common["METRIC_BOOTSTRAP"]
    else:
        if not args.seal or len(args.seal) != 64 or any(c not in "0123456789abcdef" for c in args.seal):
            raise ValueError("Specify the previously sealed blind proposal digest")
        slug = f"{SLUG}-p{args.prefix_mib}"
        deps, wheels = [f"{OWNER}/{PROPOSAL_SLUG}/{args.version}"], []
        files["los_blind_formula_scan.cpp"] = (HERE / "los_blind_formula_scan.cpp").read_bytes()
        methods = (heavy, send_prefix, probe)
        call, bootstrap = f"probe(tmp,out,{args.seal!r},{args.prefix_mib * 2**20})", ""
    constants = "\n".join(f"{name}={value!r}" for name, value in const.items())
    body = "\n".join(getsource(method) for method in methods)
    bundles = {name: common["pack"](raw) for name, raw in files.items()}
    code = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{bootstrap}
{constants}
{helper}
{body}
with tempfile.TemporaryDirectory(prefix='los-blind-formula-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {bundles!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    {call}
"""
    compile(dedent(code), slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(code)
    (args.out / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_internet=args.stage == "probe", docker_image=common["IMAGE"],
        kernel_sources=deps, dataset_sources=wheels, competition_sources=[]), indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("proposals", "probe"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seal")
    cli.add_argument("--version", type=int, default=1)
    cli.add_argument("--prefix-mib", type=int, choices=PILOT_SIZES, default=256)
    build(cli.parse_args())
