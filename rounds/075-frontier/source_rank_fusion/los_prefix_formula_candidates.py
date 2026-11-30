"""Package a reproducible capped sample of the exact LOTS formula prefix."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from textwrap import indent

import los_exact_formula_probe as exact


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-prefix-formula-candidates"
CANDIDATES = "los_prefix_formula_candidates.tsv.gz"
SEAL = "los_prefix_formula_candidates_seal.json"
CAP = 512
REPLAY_FIELDS = (
    "proposal_seal_sha256", "proposal_sha256", "revision", "prefix_sha256", "prefix_bytes",
    "complete_smiles_lines", "decoded_bytes", "trailing_partial_bytes", "heavy_counts", "heavy_disposition",
    "native_disposition", "native_formula_matches", "native_target_rows", "unresolved_within_heavy_by_composition",
    "unresolved_rows", "explicit_tetrahedral_classes", "rdkit", "rdkit_sample_discordance", "rdkit_samples_sha256",
    "scanner_sha256", "heavy_lexer_sha256",
)


def weight(ordinal):
    """Match the native unsigned splitmix64 ranking of file row numbers."""
    mask = (1 << 64) - 1
    value = (ordinal + 0x9e3779b97f4a7c15) & mask
    value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
    value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
    return value ^ (value >> 31)


def resolve_slow_candidates(spool, formulas, cap):
    """Retain precise eligible fallbacks while reproducing the broader audit totals."""
    from collections import Counter, defaultdict
    from heapq import heappush, heapreplace
    from time import monotonic

    started = monotonic()
    counts, matched, eligible, excluded = Counter(), Counter(), Counter(), defaultdict(Counter)
    heaps = defaultdict(list)
    previous = 0
    with spool.open(encoding="ascii", errors="surrogateescape") as source:
        for row in source:
            ordinal, separator, literal = row.rstrip("\n").partition("\t")
            ordinal = int(ordinal)
            if not separator or ordinal <= previous:
                raise ValueError("The unresolved stream lost its source order")
            previous = ordinal
            formula, status, components, isotopic = reference_formula(literal)
            counts["rows"] += 1
            counts[status] += 1
            counts["multi_component"] += components > 1
            counts["isotopic"] += isotopic
            if status != "neutral" or formula not in formulas:
                continue
            matched[formula] += 1
            if components != 1 or isotopic or not literal or any(not 0x21 <= ord(c) <= 0x7e for c in literal):
                reason = "multi_component" if components != 1 else "explicit_isotope" if isotopic else "non_tsv_literal"
                excluded[formula][reason] += 1
                continue
            eligible[formula] += 1
            pick = (-weight(ordinal), -ordinal, literal)
            heap = heaps[formula]
            if len(heap) < cap:
                heappush(heap, pick)
            elif pick > heap[0]:
                heapreplace(heap, pick)
    retained = sorted((-ordinal, formula, literal) for formula, heap in heaps.items() for _, ordinal, literal in heap)
    with spool.with_name("slow_candidates.tsv").open("w", encoding="ascii", newline="\n") as output:
        for ordinal, formula, literal in retained:
            output.write(f"{ordinal}\t{formula}\t{literal}\n")
    return dict(counts=dict(counts), formula_matches=dict(matched), eligible_formula_matches=dict(eligible),
                excluded_formula_matches={k: dict(v) for k, v in excluded.items()}, seconds=monotonic() - started)


def load_retained(path, formulas, expected, lane, cap, maximum_row):
    from collections import Counter, defaultdict

    retained = defaultdict(list)
    counts = Counter()
    previous = 0
    with path.open(encoding="ascii") as stream:
        for row in stream:
            ordinal, formula, literal = row.rstrip("\n").split("\t")
            ordinal = int(ordinal)
            if not (previous < ordinal <= maximum_row) or formula not in formulas or not literal:
                raise ValueError(f"Malformed {lane} candidate or repeated source row")
            previous = ordinal
            retained[formula].append((ordinal, formula, literal, lane))
            counts[formula] += 1
    if any(counts[f] != min(cap, expected.get(f, 0)) for f in formulas):
        raise ValueError(f"{lane} candidate writer did not retain its expected count")
    return retained, counts


def finish_candidates(tmp, out, exact_pin, expectation, overlay_sha, sink_sha, cap):
    from collections import Counter
    import gzip
    from heapq import nsmallest
    from itertools import chain
    from time import monotonic

    started = monotonic()
    replay = json.loads((tmp / "replay" / "los_exact_formula_prefix_result.json").read_text())
    if replay["status"] != "measured_prefix" or any(replay[k] != expectation["metrics"][k] for k in REPLAY_FIELDS):
        raise ValueError("The candidate scan did not replay the verified tetrahedral prefix")
    slow = replay["slow_exact"]
    if any(slow[k] != expectation["slow"][k] for k in ("counts", "formula_matches")):
        raise ValueError("The slow lane did not replay the verified fallback totals")
    proposal = mounted(PROPOSAL_SLUG, PROPOSAL_SEAL)
    frozen = checked(proposal, exact_pin)
    queries = checked(proposal.with_name(PROPOSAL_FILE), frozen["proposal_sha256"])["per_query"]
    matches = replay["native_formula_matches"]
    formulas = sorted(matches)
    eligible_slow = slow["eligible_formula_matches"]
    maximum_row = replay["complete_smiles_lines"]
    native, n_native = load_retained(tmp / "native_candidates.tsv", formulas, matches, "native", cap, maximum_row)
    fallback, n_fallback = load_retained(tmp / "slow_candidates.tsv", formulas, eligible_slow, "rdkit", cap, maximum_row)
    selected = []
    for formula in formulas:
        selected.extend(nsmallest(cap, chain(native[formula], fallback[formula]), key=lambda r: (weight(r[0]), r[0])))
    selected.sort()
    by_formula = {
        f: dict(native_matches=matches[f], fallback_neutral_formula_matches=slow["formula_matches"].get(f, 0),
                fallback_eligible_matches=eligible_slow.get(f, 0),
                fallback_formula_match_exclusions=slow["excluded_formula_matches"].get(f, {}),
                native_candidates_retained=n_native[f], fallback_candidates_retained=n_fallback[f],
                selected_before_validation=0, emitted_native=0, emitted_fallback=0, validation_exclusions={})
        for f in formulas
    }
    hash_tsv = sha256()
    stream_path = out / CANDIDATES
    previous = 0
    with stream_path.open("wb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0, compresslevel=6) as stream:
            header = b"source_ordinal\tformula\tsmiles\n"
            stream.write(header)
            hash_tsv.update(header)
            for ordinal, formula, literal, lane in selected:
                if ordinal <= previous:
                    raise ValueError("A row was selected twice across candidate formulas or scan lanes")
                previous = ordinal
                bucket = by_formula[formula]
                bucket["selected_before_validation"] += 1
                observed, state, components, isotopic = reference_formula(literal)
                if state != "neutral" or observed != formula or components != 1 or isotopic:
                    reason = (state if state != "neutral" else "multi_component" if components != 1 else
                              "explicit_isotope" if isotopic else "formula_disagreement")
                    excluded = bucket["validation_exclusions"]
                    excluded[reason] = excluded.get(reason, 0) + 1
                    continue
                row = f"{ordinal}\t{formula}\t{literal}\n".encode("ascii")
                stream.write(row)
                hash_tsv.update(row)
                bucket["emitted_native" if lane == "native" else "emitted_fallback"] += 1
    totals = Counter()
    sample_sizes = {}
    for formula, bucket in by_formula.items():
        matched = bucket["fallback_eligible_matches"] + sum(bucket["fallback_formula_match_exclusions"].values())
        if matched != bucket["fallback_neutral_formula_matches"]:
            raise ValueError("Fallback match classes do not sum to the verified neutral formula count")
        size = bucket["emitted_native"] + bucket["emitted_fallback"]
        if size + sum(bucket["validation_exclusions"].values()) != bucket["selected_before_validation"]:
            raise ValueError("Candidate validation did not account for every selected row")
        sample_sizes[formula] = size
        totals.update({k: v for k, v in bucket.items() if type(v) is int})
        totals["emitted_rows"] += size
    if not totals["emitted_rows"]:
        raise ValueError("The verified prefix did not yield any rankable sampled candidates")
    arms = {}
    for arm in ARMS:
        by_query = {q: sum(sample_sizes[f] for f in choices[arm]) for q, choices in queries.items()}
        arm_formulas = {f for choices in queries.values() for f in choices[arm]}
        arms[arm] = dict(formulas=len(arm_formulas), formulas_with_candidates=sum(sample_sizes[f] > 0 for f in arm_formulas),
                         queries_with_candidates=sum(n > 0 for n in by_query.values()), per_query_rows=by_query)
    emit(out / SEAL, dict(
        status="sealed", scope="A deterministic throughput sample from the byte-sorted 256 MiB publication prefix.",
        cases=len(queries), formula_count=len(formulas), cap_per_formula=cap, source_ordinal_base=1,
        selection="Lowest splitmix64 hashes per predicted formula across native and eligible fallback; revalidate without refill.",
        chemistry="Net-neutral single-component RDKit formula match without explicit isotope labels.",
        source=expectation["source"], proposal_seal_sha256=exact_pin, proposal_sha256=frozen["proposal_sha256"],
        prefix_sha256=replay["prefix_sha256"], complete_smiles_lines=maximum_row, rdkit=replay["rdkit"],
        scanner_sha256=replay["scanner_sha256"], candidate_scanner_sha256=overlay_sha, candidate_sink_sha256=sink_sha,
        heavy_lexer_sha256=replay["heavy_lexer_sha256"], path=CANDIDATES, sha256=digest(stream_path),
        raw_tsv_sha256=hash_tsv.hexdigest(), compressed_bytes=stream_path.stat().st_size, totals=dict(totals),
        by_formula=by_formula, arms=arms, native_seconds=replay["elapsed_seconds"], fallback_seconds=slow["seconds"],
        sample_validation_and_write_seconds=monotonic() - started, attribution=replay["attribution"],
    ))
    print(json.dumps({"status": "sealed", "candidates": totals["emitted_rows"], "formula_count": len(formulas),
                      "compressed_bytes": stream_path.stat().st_size}), flush=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"The frozen scanner or launcher anchor changed: {old}")
    return text.replace(old, new, 1)


def extend_scanner(source):
    """Add a bounded sample sink to a checked work copy of the exact scanner."""
    edits = (
        ("#include <queue>", '#include <queue>\n#include "los_prefix_candidate_sink.hpp"'),
        ("const char *slow_file) {", "const char *slow_file, const char *candidate_file, size_t candidate_cap) {"),
        ("    HydrogenCounter parser;", "    HydrogenCounter parser;\n    PrefixCandidateSink candidates(candidate_file, candidate_cap);"),
        ("                ++fit->second.rows;", "                ++fit->second.rows;\n                candidates.consider(rows, fit->second.text, line);"),
        ("    diagnostics.close();", "    diagnostics.close();\n    candidates.write();"),
        ('if (argc != 3 && argc != 4) {', 'if (argc != 6) {'),
        (' [unresolved.tsv]\\n";', ' unresolved.tsv candidates.tsv cap\\n";'),
        ("return scan_exact(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);",
         "return scan_exact(argv[1], argv[2], argv[3], argv[4], std::stoul(argv[5]));"),
    )
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


def build(out):
    refs = ROOT / "data/references"
    parent = json.loads((refs / "075-e180-los-exact-formula-th-prefix-2026-11-28.json").read_bytes())
    blind = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    if parent["status"] != "MEASURED" or parent["benchmark_status"] != "COMPLETE":
        raise ValueError("Wait for the independently collected tetrahedral-prefix benchmark")
    verified, pin = parent["result"], blind["proposal_seal_sha256"]
    if (verified["status"] != "measured_prefix" or verified["proposal_seal_sha256"] != pin
            or verified["prefix_sha256"] != blind["result"]["compressed_prefix_sha256"]
            or not verified["explicit_tetrahedral_classes"] or verified["rdkit_sample_discordance"] != 0
            or not verified["slow_exact"] or verified["slow_exact"]["counts"]["rows"] != verified["unresolved_rows"]):
        raise ValueError("Require a verified explicit-tetrahedral replay and complete slow-lane audit")
    scanner = (HERE / "los_exact_formula_scan.cpp").read_bytes()
    lexer = (HERE / "los_blind_formula_scan.cpp").read_bytes()
    if (sha256(scanner).hexdigest(), sha256(lexer).hexdigest()) != (verified["scanner_sha256"], verified["heavy_lexer_sha256"]):
        raise ValueError("The measured native scanner or lexer source changed")
    overlay = extend_scanner(scanner.decode()).encode()
    sink = (HERE / "los_prefix_candidate_sink.hpp").read_bytes()
    overlay_sha, sink_sha = sha256(overlay).hexdigest(), sha256(sink).hexdigest()
    expectation = dict(metrics={k: verified[k] for k in REPLAY_FIELDS},
                       slow={k: verified["slow_exact"][k] for k in ("counts", "formula_matches")},
                       source=dict(replay_ref=parent["benchmark"], replay_result_sha256=parent["result_sha256"]))
    with TemporaryDirectory(prefix="los-prefix-reuse-") as directory:
        base = Path(directory)
        exact.build(base, resolve_all=True, tetrahedral_classes=True)
        runner = (base / "run.py").read_text()
        config = json.loads((base / "kernel-metadata.json").read_text())
    config.update(id=f"{exact.OWNER}/{SLUG}", title=SLUG)
    if config["kernel_sources"] != [blind["proposal"]] or config["competition_sources"]:
        raise ValueError("Only mount the sealed anonymous prediction as a source kernel")
    runner = replace_once(runner, 'str(tmp / "los_exact_formula_scan.cpp"), "-o"',
                          'str(tmp / "los_exact_formula_candidate_scan.cpp"), "-o"')
    runner = replace_once(runner, '    command = [str(binary), str(target), str(sample)] + ([str(spool)] if resolve_all else [])',
                          '    command = [str(binary), str(target), str(sample), str(spool),\n'
                          '               str(tmp / "native_candidates.tsv"), str(CAP)]')
    runner = replace_once(runner, '    slow = resolve_slow(spool, formulas) if resolve_all else None',
                          '    slow = resolve_slow_candidates(spool, formulas, CAP)')
    runner = replace_once(runner, "with tempfile.TemporaryDirectory(prefix='los-exact-formula-') as directory:",
                          "\n".join(f"{name}={globals()[name]!r}" for name in ("CAP", "REPLAY_FIELDS", "CANDIDATES", "SEAL"))
                          + "\n\n" + "\n\n".join(map(getsource, (weight, resolve_slow_candidates, load_retained, finish_candidates)))
                          + "\n\nwith tempfile.TemporaryDirectory(prefix='los-prefix-candidates-') as directory:")
    pack = run_path(str(HERE.parent / "virtual_np/build.py"))["pack"]
    payload = {"los_exact_formula_candidate_scan.cpp": pack(overlay), "los_prefix_candidate_sink.hpp": pack(sink)}
    entry = f"""for name,(blob,pin) in {payload!r}.items():
    content=zlib.decompress(base64.b64decode(blob))
    if sha256(content).hexdigest()!=pin:raise ValueError(name)
    (tmp/name).write_bytes(content)
replay=tmp/'replay'
replay.mkdir()
probe(tmp,replay,{pin!r},True,True)
finish_candidates(tmp,out,{pin!r},{expectation!r},{overlay_sha!r},{sink_sha!r},CAP)"""
    runner = replace_once(runner, f"    probe(tmp,out,{pin!r},True,True)", indent(entry, "    "))
    compile(runner, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    (out / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runner.encode()).hexdigest(), scanner_overlay_sha256=overlay_sha, sink_sha256=sink_sha)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
