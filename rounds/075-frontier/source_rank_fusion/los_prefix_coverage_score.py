"""Measure exact identity retention before ranking the frozen LOTS E18057 prefix sample."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from los_blind_formula_probe import ARMS, E180_PINS, PROPOSAL_FILE, PROPOSAL_SEAL, heavy
from los_formula_reachability import RESULT as REACH_RESULT, ROWS as REACH_ROWS
from los_full_fingerprint_rerank import GRADE_FILE, GRADE_ROWS, PPM, VIEWS, within_native
from los_prefix_formula_candidates import SEAL as CANDIDATE_SEAL
from los_weighted_morgan_shortlist import ARRAY, BIT_PIN, C34_SEAL, N_BITS, QUERY_PIN, SEAL, frozen_inputs, stream_rows
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-e18057-prefix-coverage-score"
RESULT = "e18057_los_prefix_coverage_result.json"
ROWS = "e18057_los_prefix_coverage_rows.csv"


def csv_by_query(path, expected_pin):
    if digest(path) != expected_pin:
        raise ValueError(f"Independent score rows changed: {path.name}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_query = {r["molecule_id"]: r for r in rows}
    if len(rows) != 57 or len(by_query) != 57:
        raise ValueError("Each independent scorer requires the original 57 distinct queries")
    return by_query


def sample_evidence(path, seal, signatures, expected, raw_keys):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    identify = identity_function()
    counts = Counter()
    by_signature = defaultdict(set)
    for identity, query in expected.items():
        by_signature[identity[1]].add(query)
    formula_signatures = {
        formula: tuple(sorted((element, int(count or "1"))
                              for element, count in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
                              if element != "H"))
        for formula in signatures
    }
    hits = defaultdict(list)
    last = 0
    examined = 0
    for ordinal, formula, literal in stream_rows(path):
        if not last < ordinal <= seal["complete_smiles_lines"] or formula not in formula_signatures or not literal:
            raise ValueError("Frozen sample row cannot be assigned to its ordinal and formula")
        last = ordinal
        counts[formula] += 1
        same_heavy = by_signature.get(formula_signatures[formula])
        if not same_heavy:
            continue
        examined += 1
        mol = Chem.MolFromSmiles(literal)
        if (mol is None or hill(CalcMolFormula(mol)) != formula or Chem.GetFormalCharge(mol)
                or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetIsotope() for a in mol.GetAtoms())):
            raise ValueError("Previously validated candidate chemistry changed")
        normalized = expected.get(identify(literal))
        raw_match = raw_keys.get((Chem.MolToInchiKey(mol)[:14], formula_signatures[formula]))
        for query in {normalized, raw_match} - {None}:
            hits[query].append((formula, CalcExactMolWt(mol), normalized == query, raw_match == query))
    checked_counts = {f: item["emitted_native"] + item["emitted_fallback"] for f, item in seal["by_formula"].items()}
    if (sum(counts.values()) != seal["totals"]["emitted_rows"] or set(counts) - checked_counts.keys()
            or any(counts[f] != n for f, n in checked_counts.items())):
        raise ValueError("Sample row census no longer matches the sealed per-formula accounting")
    return hits, examined, counts


def grade(out, sources, pins):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Exact identities require the competition's RDKit")

    def asset(key, file):
        return mounted(sources[key].split("/")[1], file)

    ids, _, _, masses, proposals, _ = frozen_inputs(dict(pins, proposal_ref=sources["proposal"], cache_ref=sources["cache"]))
    centers = dict(zip(ids, masses, strict=True))
    proposal_file = asset("proposal", PROPOSAL_FILE)
    signatures = checked(proposal_file, pins["proposal_payload"])["formula_to_heavy"]
    if (set(signatures) != {f for arms in proposals.values() for choices in arms.values() for f in choices}
            or any(heavy(f) != sig for f, sig in signatures.items())):
        raise ValueError("Candidate formula inventory diverged from blind proposals")

    reach_path = asset("reach", REACH_RESULT)
    reach = checked(reach_path, pins["reach"])
    reach_rows = csv_by_query(reach_path.with_name(REACH_ROWS), reach["rows_sha256"])
    previous_path = asset("grade", GRADE_FILE)
    previous = checked(previous_path, pins["grade"])
    grade_rows = csv_by_query(previous_path.with_name(GRADE_ROWS), previous["rows_sha256"])
    expected_sources = dict(candidate_ref=sources["candidate"], candidate_file=pins["candidate_file"],
                            candidate_sha256=pins["candidate"])
    if (reach["status"] != "scored" or reach["witnessed_cases"] != 43 or reach["witnessed_stock_misses"] != 42
            or reach["pins"]["proposal_seal"] != pins["proposal"] or reach["pins"]["labels"] != pins["labels"]
            or reach["pins"]["membership_result"] != pins["membership"] or previous["status"] != "scored"
            or previous["proposal_seal_sha256"] != pins["proposal"] or previous["labels_sha256"] != pins["labels"]
            or previous["native_ppm"] != PPM or previous["shortlist_seal_sha256"] != pins["shortlist"]
            or any(previous["shortlist_input_scope"][k] != v for k, v in expected_sources.items())
            or reach_rows.keys() != centers.keys() or grade_rows.keys() != centers.keys()):
        raise ValueError("The original independent reachability and ranking results must bind this sample")

    label_path = asset("labels", "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("Independent labels changed")
    rows = pq.read_table(label_path, columns=["molecule_id", "truth_key", "truth_smiles", "heavy"]).to_pylist()
    if len(rows) != 57 or {r["molecule_id"] for r in rows} != centers.keys():
        raise ValueError("Independent scorer needs the original label roster")

    candidate_path = asset("candidate", pins["candidate_file"])
    seal = checked(candidate_path.with_name(CANDIDATE_SEAL), pins["candidate_seal"])
    if (seal["status"] != "sealed" or seal["proposal_seal_sha256"] != pins["proposal"]
            or seal["proposal_sha256"] != pins["proposal_payload"] or seal["prefix_sha256"] != pins["prefix"]
            or seal["path"] != candidate_path.name or seal["sha256"] != pins["candidate"]
            or seal["totals"]["emitted_rows"] != 75_295 or seal["cap_per_formula"] != 512
            or set(seal["by_formula"]) != set(signatures) or digest(candidate_path) != pins["candidate"]):
        raise ValueError("Candidate checksum or original deterministic prefix sample changed")
    with gzip.open(candidate_path, "rb") as stream:
        if sha256(stream.read()).hexdigest() != seal["raw_tsv_sha256"]:
            raise ValueError("Decoded candidate checksum differs")

    expected, raw_keys, formulas = {}, {}, {}
    identify = identity_function()
    for label in rows:
        query, literal = label["molecule_id"], label["truth_smiles"]
        truth = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        mol = Chem.MolFromSmiles(literal)
        if mol is None or identify(literal) != truth or truth in expected:
            raise ValueError("A label changed its unique official identity")
        raw = (Chem.MolToInchiKey(mol)[:14], truth[1])
        if len(raw[0]) != 14 or raw in raw_keys:
            raise ValueError("A label changed its unique raw connectivity key")
        expected[truth], raw_keys[raw], formulas[query] = query, query, CalcMolFormula(mol)

    hits, examined, counts = sample_evidence(candidate_path, seal, signatures, expected, raw_keys)
    report_rows = []
    for query in sorted(ids):
        reach_row, grade_row = reach_rows[query], grade_rows[query]
        stock_rank = int(grade_row["stock_rank"])
        if int(reach_row["stock_rank"]) != stock_rank or reach_row["lot_witness"] not in {"False", "True"}:
            raise ValueError("Archived baseline or published exact alias does not agree")
        row = dict(molecule_id=query, stock_rank=stock_rank, full_catalog_witness=reach_row["lot_witness"] == "True",
                   witness_formula_verified=reach_row["formula_status"] == "verified",
                   sample_official_rows=sum(official for _, _, official, _ in hits[query]),
                   sample_raw_rows=sum(raw for _, _, _, raw in hits[query]))
        for arm in ARMS:
            allowed, formula = proposals[query][arm], formulas[query]
            formula_rank = allowed.index(formula) + 1 if formula in allowed else 0
            if (formula_rank != int(grade_row[f"{arm}_formula_rank"])
                    or reach_row["formula_status"] == "verified" and formula_rank != int(reach_row[arm])):
                raise ValueError("Independent truth-formula reachability and actual proposals disagree")
            row[f"{arm}__formula_rank"] = formula_rank
            row[f"{arm}__candidate_rows"] = sum(counts[f] for f in allowed)
            row[f"{arm}__truth_formula_rows"] = counts[formula] if formula_rank else 0
            for view in VIEWS:
                metrics = f"{arm}__{view}__"
                applicable = [h for h in hits[query] if h[0] in allowed
                              and (view == "formula" or within_native(h[1], centers[query]))]
                row[metrics + "sample_official_rows"] = sum(h[2] for h in applicable)
                row[metrics + "sample_raw_rows"] = sum(h[3] for h in applicable)
                for stage in ("coarse_rank", "full_top100_rank", "lots_top25_rank", "stock_head20_new5_rank"):
                    row[metrics + stage] = int(grade_row[metrics + stage])
                if any(row[metrics + later] and not row[metrics + earlier] for later, earlier in (
                        ("coarse_rank", "sample_official_rows"), ("full_top100_rank", "coarse_rank"),
                        ("lots_top25_rank", "full_top100_rank"))):
                    raise ValueError("Archived ranking identity did not exist in its upstream stage")
        report_rows.append(row)
    groups = {"all": report_rows, "stock_misses": [r for r in report_rows if not r["stock_rank"]]}
    output = out / ROWS
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report_rows)
    result = dict(status="audited", cases=57, candidate_rows=sum(counts.values()), identity_examined_rows=examined,
                  rows_sha256=digest(output), sources=sources, pins=pins,
                  groups={name: summarize(group) for name, group in groups.items()},
                  scope=("This counts exact normalized competition identity and pre-canonicalization InChIKey "
                         "connectivity among the complete sealed 75,295-row sample. Full-catalog witnesses are "
                         "independent exact aliases, not a guarantee of shortlist recovery. Sample absence does "
                         "not separate the lexical prefix boundary from the per-formula 512-row sample cap."))
    emit(out / RESULT, result)
    print(json.dumps({key: result[key] for key in ("status", "candidate_rows", "identity_examined_rows")}))


def summarize(rows):
    result = dict(cases=len(rows), full_catalog_witnesses=sum(r["full_catalog_witness"] for r in rows),
                  sample_official_hits=sum(r["sample_official_rows"] > 0 for r in rows),
                  sample_raw_hits=sum(r["sample_raw_rows"] > 0 for r in rows), arms={})
    for arm in ARMS:
        subset = dict(reachable_witnesses=sum(r["full_catalog_witness"] and r["witness_formula_verified"]
                                              and r[f"{arm}__formula_rank"] > 0 for r in rows),
                      cases_with_candidates=sum(r[f"{arm}__candidate_rows"] > 0 for r in rows),
                      cases_with_truth_formula_candidates=sum(r[f"{arm}__truth_formula_rows"] > 0 for r in rows), views={})
        for view in VIEWS:
            prefix = f"{arm}__{view}__"
            subset["views"][view] = {k: sum(bool(r[prefix + field]) for r in rows) for k, field in (
                ("sample_official_hits", "sample_official_rows"), ("sample_raw_hits", "sample_raw_rows"),
                ("coarse_hits", "coarse_rank"), ("full_top100_hits", "full_top100_rank"),
                ("lots_top25_hits", "lots_top25_rank"), ("stock_head20_new5_hits", "stock_head20_new5_rank"))}
        result["arms"][arm] = subset
    return result


def build(out):
    def receipt(name):
        return json.loads((ROOT / "data/references" / f"075-{name}-2026-11-28.json").read_bytes())

    blind, cache, sample, reach, previous, labels, membership = (receipt(name) for name in (
        "e180-los-blind-formula-prefix", "e18057-c34-query-cache", "e180-los-prefix-candidates",
        "e180-los-formula-reachability", "e180-los-full-fingerprint", "0511-e18057-confirmation", "e180-los-membership"))
    if (blind["proposal_status"], cache["cache_status"], sample["candidate_status"], reach["benchmark_status"],
            previous["scorer_status"], labels["status"], membership["status"]) != (
            "COMPLETE", "COMPLETE", "COMPLETE", "COMPLETE", "COMPLETE", "SCORED", "AUDITED"):
        raise ValueError("Require completed independent label, sample and prediction inputs")
    candidate = sample["candidate_seal"]
    sources = dict(proposal=blind["proposal"], cache=cache["cache"], candidate=sample["candidate"],
                   reach=reach["benchmark"], grade=previous["scorer"], labels=labels["selection"])
    pins = dict(proposal=blind["proposal_seal_sha256"], proposal_payload=blind["proposal_seal"]["proposal_sha256"],
                cache=cache["seal_sha256"], candidate_seal=sample["candidate_seal_sha256"],
                candidate=candidate["sha256"], candidate_file=candidate["path"], prefix=candidate["prefix_sha256"],
                reach=reach["result_sha256"], grade=previous["result_sha256"], labels=labels["labels_sha256"],
                membership=membership["result_sha256"], shortlist=sample["shortlist_seal_sha256"])
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    names = ("ARMS", "ARRAY", "BIT_PIN", "C34_SEAL", "CANDIDATE_SEAL", "E180_PINS", "GRADE_FILE", "GRADE_ROWS",
             "N_BITS", "PPM", "PROPOSAL_FILE", "PROPOSAL_SEAL", "QUERY_PIN", "REACH_RESULT", "REACH_ROWS", "RESULT",
             "ROWS", "SEAL", "VIEWS")
    code = "\n\n".join((
        "import csv,gzip,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={globals()[key]!r}" for key in names), helpers, identity,
        *(getsource(fn) for fn in (heavy, frozen_inputs, stream_rows, within_native, csv_by_query, sample_evidence,
                                   summarize, grade)),
        f"grade(out,{sources!r},{pins!r})\n",
    ))
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"jiyujia/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                kernel_sources=list(sources.values()), dataset_sources=[common["WHEEL"] + "/1"], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return sha256(code.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    print(build(cli.parse_args().out))
