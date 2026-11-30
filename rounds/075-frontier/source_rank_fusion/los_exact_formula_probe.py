"""Package a blind Kaggle CPU prefix probe for complete LOTS formulas."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from los_blind_formula_probe import (ARMS, CASES, E180_PINS, FIRST, OWNER, PREFIX_BYTES, PROPOSAL_FILE,
                                     PROPOSAL_SEAL, PROPOSAL_SLUG, REPOSITORY, REVISION, SPECTRA, heavy, send_prefix)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-exact-formula-p256"
SCOPE = (
    "The original 256 MiB publisher prefix is byte-sorted. This run measures processing cost and candidate "
    "counts within that prefix. The native stage accounts for explicit and implicit H only in its supported "
    "OpenSMILES subset. It routes ambiguous records to unresolved counts; optional exact fallback streams every "
    "such record through metric RDKit. Outcomes from deterministic RDKit samples qualify the native comparison, "
    "which does not certify molecular validity in the unsampled lines. No labels, reference structures or spectra "
    "enter the scan. Formula and isotope-resolved precursor mass are separate gates."
)
SAMPLE_BUDGET = 192
EXACT_BINS = ("ready", "atom", "bracket", "charge", "isotope", "fragments", "aromatic", "graph", "valence", "capacity")
HEAVY_BINS = ("lexed_within_elements", "foreign_element", "wildcard", "unsupported_lexical", "empty_heavy")


def reference_formula(literal):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    try:
        mol = Chem.MolFromSmiles(literal)
    except (ValueError, RuntimeError):
        mol = None
    if mol is None:
        return "", "invalid_rdkit", 0, False
    fragments = len(Chem.GetMolFrags(mol))
    isotopic = any(a.GetIsotope() for a in mol.GetAtoms())
    if Chem.GetFormalCharge(mol):
        return CalcMolFormula(mol), "nonneutral", fragments, isotopic
    formula = hill(CalcMolFormula(mol))
    return formula or "", "neutral" if formula else "formula_unavailable", fragments, isotopic


def audit_samples(path, verified, formulas):
    from collections import Counter, defaultdict
    import csv

    groups = defaultdict(Counter)
    ordinals = set()
    with path.open(newline="", encoding="ascii") as fp, verified.open("w", newline="", encoding="utf-8") as out:
        entries = csv.reader(fp, delimiter="\t", quoting=csv.QUOTE_NONE)
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("stratum", "source_row", "smiles", "native_formula", "rdkit_formula", "rdkit_status",
                         "fragments", "isotopic", "comparison"))
        for mode, ordinal, h, heavy_text, predicted, literal in entries:
            ordinal, h = int(ordinal), int(h)
            if ordinal in ordinals or ordinal <= 0:
                raise ValueError("Repeated or invalid sample ordinal")
            ordinals.add(ordinal)
            group = groups[mode]
            group["sampled"] += 1
            if group["sampled"] > SAMPLE_BUDGET:
                raise ValueError("Stratified sample exceeded its fixed budget")
            reference, status, fragments, isotopic = reference_formula(literal)
            group[status] += 1
            group["rdkit_multi_component"] += fragments > 1
            group["rdkit_isotopic"] += isotopic
            actual_match = status == "neutral" and reference in formulas
            native_formula = ""
            if mode in ("fast_match", "fast_nonmatch", "fast_tetrahedral_match", "fast_tetrahedral_nonmatch"):
                native_formula = hill(heavy_text + ("H" if h == 1 else f"H{h}" if h > 1 else ""))
                if h < 0 or not native_formula or (predicted or None) != (native_formula if native_formula in formulas else None):
                    raise ValueError("Native sample hydrogen accounting does not bind the reported candidate")
                if status != "neutral" or fragments != 1 or isotopic:
                    comparison = "unsupported_claim"
                elif native_formula != reference:
                    comparison = "formula_disagreement"
                else:
                    comparison = "formula_agreement"
            elif mode in ("heavy_miss", "foreign_element"):
                comparison = "heavy_false_negative" if actual_match else "expected_heavy_rejection"
            else:
                comparison = "slow_formula_match" if actual_match else "slow_other"
            group[comparison] += 1
            group["rdkit_target_formula"] += actual_match
            writer.writerow((mode, ordinal, literal, native_formula, reference, status, fragments, isotopic, comparison))
    return {k: dict(v) for k, v in sorted(groups.items())}


def resolve_slow(spool, formulas):
    from collections import Counter
    import time

    start = time.monotonic()
    counts, matched = Counter(), Counter()
    with spool.open(encoding="ascii", errors="surrogateescape") as f:
        last = 0
        for row in f:
            ordinal, sep, literal = row.rstrip("\n").partition("\t")
            ordinal = int(ordinal)
            if not sep or ordinal <= last:
                raise ValueError("Unresolved stream lost its source order")
            last = ordinal
            formula, status, fragments, isotopic = reference_formula(literal)
            counts["rows"] += 1
            counts[status] += 1
            counts["multi_component"] += fragments > 1
            counts["isotopic"] += isotopic
            if status == "neutral" and formula in formulas:
                matched[formula] += 1
    return dict(counts=counts, formula_matches=matched, seconds=time.monotonic() - start)


def probe(tmp, out, pin, resolve_all, tetrahedral_classes=False):
    import re
    import resource
    import shutil
    import subprocess
    import sys
    import time

    import requests
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the frozen competition formula runtime")
    RDLogger.DisableLog("rdApp.*")
    source = mounted(PROPOSAL_SLUG, PROPOSAL_SEAL)
    seal = checked(source, pin)
    data = checked(source.with_name(PROPOSAL_FILE), seal["proposal_sha256"])
    queries = data["per_query"]
    if (seal["status"] != "sealed" or seal["inputs"] != E180_PINS or (seal["cases"], seal["spectra"]) != (CASES, SPECTRA)
            or len(queries) != CASES or any(set(row) != set(ARMS) or any(len(a) > 5 for a in row.values()) for row in queries.values())):
        raise ValueError("The blind formula proposals changed")
    formulas = {f for row in queries.values() for arm in row.values() for f in arm}
    composition = {f: heavy(f) for f in formulas}
    if (composition != data["formula_to_heavy"] or len(formulas) != seal["distinct_formulas"]
            or set(composition.values()) != EXPECTED_HEAVY.keys() or any(hill(f) != f for f in formulas)):
        raise ValueError("Complete formulas differ from the original heavy-formula probe")
    target = tmp / "formulas.tsv"
    lines = []
    for formula in sorted(formulas, key=lambda f: (composition[f], f)):
        counts = dict(re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)?", formula))
        h = (int(counts["H"]) if counts["H"] else 1) if "H" in counts else 0
        lines.append(f"{composition[formula]}\t{h}\t{formula}\n")
    target.write_text("".join(lines), encoding="ascii")
    binary = tmp / "los_exact_formula_scan"
    compiler_flags = ["-DLOS_EXPLICIT_TETRAHEDRAL=1"] if tetrahedral_classes else []
    subprocess.run(["c++", "-O3", "-std=c++17", *compiler_flags, str(tmp / "los_exact_formula_scan.cpp"), "-o", str(binary)],
                   check=True, timeout=180)
    if shutil.which("zstd"):
        decoder = ["zstd", "-d", "-c", "--long=31"]
        implementation = subprocess.check_output(["zstd", "--version"], text=True).strip()
    else:
        import zstandard

        decoder = [sys.executable, "-c", "import shutil,sys,zstandard; "
                   "r=zstandard.ZstdDecompressor(max_window_size=2147483648).stream_reader(sys.stdin.buffer); "
                   "shutil.copyfileobj(r,sys.stdout.buffer,1024*1024)"]
        implementation = f"python-zstandard {zstandard.__version__}"
    sample = tmp / "diagnostics.tsv"
    spool = tmp / "unresolved.tsv"
    command = [str(binary), str(target), str(sample)] + ([str(spool)] if resolve_all else [])
    started = time.monotonic()
    with (tmp / "decoder.stderr").open("wb+") as errors, requests.Session() as client:
        with subprocess.Popen(decoder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors) as decompress:
            with subprocess.Popen(command, stdin=decompress.stdout, stdout=subprocess.PIPE, text=True) as scan:
                decompress.stdout.close()
                try:
                    compressed_sha, redirects = send_prefix(client, decompress.stdin, errors, PREFIX_BYTES)
                finally:
                    decompress.stdin.close()
                records = scan.communicate(timeout=1200)[0].splitlines()
                decoder_status = decompress.wait(timeout=1200)
                errors.seek(0)
                diagnostic = errors.read().decode(errors="replace").strip()
                if (scan.returncode or not records or
                    (decoder_status and not re.search(r"premature end|unexpected end|incomplete", diagnostic, re.I))):
                    raise RuntimeError("Native formula scan or Zstandard failed: " + diagnostic[-600:])
    elapsed = time.monotonic() - started
    record = records.pop().split("\t")
    if len(record) != 11 or record[0] != "stream":
        raise ValueError("Malformed native scan summary")
    rows, decoded, tail, collisions, hits, *heavy_bins = map(int, record[1:])
    wide, unresolved, exact, counts = {}, {}, {}, {}
    for record in records:
        kind, key, count, *extra = record.split("\t")
        dest = {"heavy": wide, "formula": counts, "exact": exact}[kind]
        if key in dest or len(extra) != (kind == "heavy"):
            raise ValueError("Duplicate or malformed native histogram key")
        dest[key] = int(count)
        if extra:
            unresolved[key] = int(extra[0])
    if (rows != EXPECTED_PREFIX["complete_smiles_lines"] or decoded != EXPECTED_PREFIX["decoded_bytes"]
            or tail != EXPECTED_TAIL or sum(heavy_bins) != rows or wide != EXPECTED_HEAVY
            or counts.keys() != formulas or exact.keys() != set(EXACT_BINS) or hits != sum(counts.values())
            or hits > exact["ready"] or sum(exact.values()) != sum(wide.values())
            or sum(unresolved.values()) + exact["ready"] != sum(wide.values())
            or any(unresolved[key] > wide[key] for key in wide) or any(v < 0 for d in (counts, exact, wide, unresolved) for v in d.values())):
        raise ValueError("The exact prefix failed to reproduce the sealed heavy histogram and source geometry")
    lexical = dict(zip(HEAVY_BINS, heavy_bins, strict=True))
    slow_rows = sum(unresolved.values()) + sum(lexical[k] for k in HEAVY_BINS[2:])
    sample_report = out / "los_exact_formula_prefix_rdkit_samples.tsv"
    comparisons = audit_samples(sample, sample_report, formulas)
    discordance = sum(r.get(k, 0) for r in comparisons.values() for k in
                      ("unsupported_claim", "formula_disagreement", "heavy_false_negative"))
    slow = resolve_slow(spool, formulas) if resolve_all else None
    if slow is not None and slow["counts"]["rows"] != slow_rows:
        raise ValueError("Exact fallback did not consume every unresolved row")
    effective = {f: counts[f] + (slow["formula_matches"].get(f, 0) if slow else 0) for f in formulas}
    arms = {}
    for arm in ARMS:
        unique_formulas = {f for row in queries.values() for f in row[arm]}
        sizes = {q: sum(effective[f] for f in row[arm]) for q, row in queries.items()}
        unresolved_in_groups = sum(unresolved[h] for h in {composition[f] for f in unique_formulas})
        arms[arm] = dict(formulas=len(unique_formulas), query_row_pairs=sum(sizes.values()), unique_rows=sum(effective[f] for f in unique_formulas),
                         per_query=sizes, unresolved_within_heavy_groups=unresolved_in_groups,
                         median_per_query=sorted(sizes.values())[len(sizes)//2], max_per_query=max(sizes.values()))
    total_lexical_unresolved = sum(lexical[k] for k in HEAVY_BINS[2:])
    result = dict(status="measured_prefix", cases=CASES, proposal_seal_sha256=pin, proposal_sha256=seal["proposal_sha256"],
                  revision=REVISION, prefix_sha256=compressed_sha, prefix_bytes=PREFIX_BYTES, prefix_lfs_pins=redirects,
                  complete_smiles_lines=rows, decoded_bytes=decoded, trailing_partial_bytes=tail, elapsed_seconds=elapsed,
                  rows_per_second=rows / elapsed, subprocess_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  decoder=implementation, decoder_exit=decoder_status, decoder_note=diagnostic[-400:],
                  heavy_hash_collisions=collisions, heavy_counts=wide, heavy_disposition=lexical,
                  native_disposition=exact, native_formula_matches=counts, native_target_rows=hits,
                  unresolved_within_heavy_by_composition=unresolved, unresolved_rows=slow_rows,
                  unresolved_outside_heavy_groups=total_lexical_unresolved, unresolved_fraction_of_prefix=slow_rows / rows,
                  unresolved_fraction_of_heavy=sum(unresolved.values()) / sum(wide.values()), slow_exact=slow, arms=arms,
                  rdkit=rdBase.rdkitVersion, rdkit_hash_sample=comparisons, rdkit_sample_discordance=discordance,
                  explicit_tetrahedral_classes=tetrahedral_classes,
                  rdkit_samples_sha256=digest(sample_report), scanner_sha256=digest(tmp / "los_exact_formula_scan.cpp"),
                  heavy_lexer_sha256=digest(tmp / "los_blind_formula_scan.cpp"), scope=SCOPE, attribution=ATTRIBUTION)
    emit(out / "los_exact_formula_prefix_result.json", result)
    print(json.dumps({k: result[k] for k in ("status", "rows_per_second", "native_target_rows", "unresolved_rows",
                                            "unresolved_fraction_of_heavy", "rdkit_sample_discordance")}), flush=True)


def build(out, resolve_all, tetrahedral_classes=False):
    from real_trace_build import functions

    refs = ROOT / "data/references"
    catalogs = json.loads((refs / "075-e180-open-structure-catalogs-2026-11-28.json").read_bytes())["lots_of_smiles"]
    prior = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    former, proposal_seal = prior["result"], prior["proposal_seal_sha256"]
    if (prior["status"] != "MEASURED" or prior["proposal_status"] != "COMPLETE" or prior["probe_status"] != "COMPLETE"
            or former["proposal_seal_sha256"] != proposal_seal or former["revision"] != REVISION
            or former["compressed_prefix_bytes"] != PREFIX_BYTES or former["first_part"] != FIRST
            or catalogs["mirror_revision"] != REVISION or not prior["proposal"].startswith(f"{OWNER}/{PROPOSAL_SLUG}/")):
        raise ValueError("Require the previously verified formula and prefix snapshot")
    names = ("los_blind_formula_scan.cpp", "los_exact_formula_scan.cpp")
    files = {name: (HERE / name).read_bytes() for name in names}
    if sha256(files[names[0]]).hexdigest() != former["scanner_sha256"]:
        raise ValueError("The frozen heavy prefilter changed")
    parts = {r["file"]: {k: r[k] for k in ("bytes", "sha256")} for r in catalogs["parts"]}
    if parts[FIRST]["sha256"] != former["part_lfs_sha256"]:
        raise ValueError("Unexpected publisher part pin")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    environment = {k: globals()[k] for k in ("ARMS", "CASES", "E180_PINS", "FIRST", "PREFIX_BYTES", "PROPOSAL_FILE",
                   "PROPOSAL_SEAL", "PROPOSAL_SLUG", "REPOSITORY", "REVISION", "SPECTRA", "SCOPE", "SAMPLE_BUDGET",
                   "EXACT_BINS", "HEAVY_BINS")}
    environment.update(PARTS=parts, ATTRIBUTION=catalogs["attribution"], EXPECTED_HEAVY=former["distribution"],
                       EXPECTED_TAIL=former["trailing_partial_bytes"], EXPECTED_PREFIX={k: former[k] for k in
                       ("compressed_prefix_sha256", "complete_smiles_lines", "decoded_bytes")})
    constants = "\n".join(f"{k}={v!r}" for k, v in environment.items())
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    methods = "\n".join(map(getsource, (heavy, send_prefix, reference_formula, audit_samples, resolve_slow, probe)))
    bundles = {name: common["pack"](raw) for name, raw in files.items()}
    invocation = f"probe(tmp,out,{proposal_seal!r},{resolve_all!r},{tetrahedral_classes!r})\n"
    runner = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{constants}
{helpers}
{methods}
with tempfile.TemporaryDirectory(prefix='los-exact-formula-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {bundles!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
{indent(invocation,'    ')}"""
    slug = SLUG + ("-th" if tetrahedral_classes else "") + ("-slow" if resolve_all else "")
    compile(runner, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(runner)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=True, docker_image=common["IMAGE"],
                    kernel_sources=[prior["proposal"]], dataset_sources=[common["WHEEL"]], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--resolve-all-slow", action="store_true")
    cli.add_argument("--tetrahedral-classes", action="store_true")
    options = cli.parse_args()
    build(options.out, options.resolve_all_slow, options.tetrahedral_classes)
