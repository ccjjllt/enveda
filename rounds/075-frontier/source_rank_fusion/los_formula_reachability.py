"""Score formula reachability from frozen E18057 proposals and independent LOTS witnesses."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from los_blind_formula_probe import ARMS, CASES, PROPOSAL_FILE, PROPOSAL_SEAL, SPECTRA, heavy
from los_membership import CORPUS_ROWS, CORPUS_SHA, LABELS, OWNER, REVISION


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-formula-reachability"
RESULT = "los_formula_reachability_result.json"
ROWS = "los_formula_reachability_rows.csv"
CUTOFFS = (1, 2, 3, 4, 5)


def neutral_formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return hill(CalcMolFormula(mol))


def summarize(rows):
    from itertools import combinations

    by_arm = {}
    for arm in ARMS:
        ranks = [r[arm] for r in rows if r["formula_status"] == "verified"]
        by_arm[arm] = dict(
            cases_with_proposals=sum(r[arm + "_size"] > 0 for r in rows),
            cumulative_hits={k: sum(0 < rank <= k for rank in ranks) for k in CUTOFFS},
        )
    pairs = {}
    for left, right in combinations(ARMS, 2):
        pair = {}
        for k in CUTOFFS:
            a = {r["molecule_id"] for r in rows if r["formula_status"] == "verified" and 0 < r[left] <= k}
            b = {r["molecule_id"] for r in rows if r["formula_status"] == "verified" and 0 < r[right] <= k}
            pair[k] = dict(union=len(a | b), both=len(a & b), left_only=len(a - b), right_only=len(b - a))
        pairs[left + "__" + right] = pair
    return dict(
        cases=len(rows),
        formula_verified=sum(r["formula_status"] == "verified" for r in rows),
        by_arm=by_arm,
        pairwise_union=pairs,
    )


def grade(tmp, out, sources, pins):
    import csv
    from collections import Counter

    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from c39_request_cache import identity_function

    def asset(key, name):
        return mounted(sources[key].split("/")[1], name)

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Use the competition RDKit version for both aliases and labels")
    prop_path = asset("proposals", PROPOSAL_SEAL)
    prop = checked(prop_path, pins["proposal_seal"])
    proposals = checked(prop_path.with_name(PROPOSAL_FILE), pins["proposal_payload"])
    if (prop["status"], prop["cases"], prop["spectra"], prop["proposal_sha256"],
            prop["inputs"]["query_manifest"], prop["inputs"]["koushik_seal"]) != (
            "sealed", CASES, SPECTRA, pins["proposal_payload"], pins["query_manifest"], pins["stock_seal"]):
        raise ValueError("The proposal archive no longer binds the anonymous E18057 cohort")
    queries, signatures = proposals["per_query"], proposals["formula_to_heavy"]
    if len(queries) != CASES or any(set(arms) != set(ARMS) for arms in queries.values()):
        raise ValueError("The frozen query roster or arms changed")
    formulas = set()
    for arms in queries.values():
        for slate in arms.values():
            if (not isinstance(slate, list) or len(slate) > 5 or len(slate) != len(set(slate))
                    or any(hill(f) != f or signatures.get(f) != heavy(f) for f in slate)):
                raise ValueError("Expected ranked, distinct, normalized formula proposals")
            formulas.update(slate)
    if (formulas != set(signatures) or len(formulas) != prop["distinct_formulas"]
            or len(set(signatures.values())) != prop["distinct_heavy_compositions"]):
        raise ValueError("The exact formula inventory differs from the proposal seal")

    membership = checked(asset("membership", "los_e180_membership_result.json"), pins["membership_result"])
    witness_ids = membership["matched_query_ids"]
    if (membership["status"], membership["cases"], membership["rows"], membership["corpus_sha256"],
            membership["revision"], membership["targets_seal_sha256"], membership["exact_serializations"],
            membership["exact_structure_witnesses"], membership["new_vs_stock"], membership["original_stock_hits"],
            membership["witnesses_by_input_form"]["published"]) != (
            "audited", CASES, CORPUS_ROWS, CORPUS_SHA, REVISION, pins["target_seal"], 44, 43, 42, 1, 43
    ) or len(witness_ids) != 43 or len(set(witness_ids)) != 43 or not set(witness_ids) <= set(queries):
        raise ValueError("All 43 cases must be witnessed through their author-canonical published alias")

    target_path = asset("targets", "los_e180_targets_seal.json")
    targets = checked(target_path, pins["target_seal"])
    literals_path = target_path.with_name("los_e180_targets.txt")
    if (targets["status"], targets["cases"], targets["serializations"], targets["corpus_sha256"],
            targets["labels_sha256"], targets["stock_seal_sha256"], digest(literals_path)) != (
            "sealed", CASES, membership["target_serializations"], CORPUS_SHA,
            pins["labels"], pins["stock_seal"], targets["targets_sha256"]):
        raise ValueError("Canonical aliases do not bind the membership and label archives")
    mapping = checked(target_path.with_name("los_e180_targets_map.json"), targets["mapping_sha256"])
    stock = mapping["stock_ranks"]
    if (stock.keys() != queries.keys() or any(type(rank) is not int or not 0 <= rank <= 25 for rank in stock.values())
            or sum(map(bool, stock.values())) != 1 or sum(stock[q] == 0 for q in witness_ids) != 42):
        raise ValueError("The frozen stock control must have one hit and 42 witnessed misses")
    published = {}
    target_lines = literals_path.read_text(encoding="ascii").splitlines()
    if len(target_lines) != targets["serializations"] or target_lines != sorted(set(target_lines)):
        raise ValueError("Unexpected author-canonical target roster")
    for literal, entries in zip(target_lines, mapping["rows"], strict=True):
        for entry in entries:
            q = entry["molecule_id"]
            if q not in queries:
                raise ValueError("Unbound alias case")
            if "published" in entry["forms"]:
                if q in published:
                    raise ValueError("More than one author-canonical published alias for a case")
                published[q] = literal
    if published.keys() != queries.keys():
        raise ValueError("Each case needs precisely one author-canonical published alias")

    label_path = asset("labels", "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("Changed external reference labels")
    table = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy"]).to_pylist()
    labels = {r["molecule_id"]: r for r in table}
    if len(table) != CASES or labels.keys() != queries.keys():
        raise ValueError("Label and proposal case rosters disagree")

    identify = identity_function()
    rows = []
    status = Counter()
    witnesses = set(witness_ids)
    for q in sorted(queries):
        label = labels[q]
        truth = (label["truth_key"], tuple((element, count) for element, count in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != truth:
            raise ValueError("Changed reference identity")
        reference = neutral_formula(label["truth_smiles"])
        if reference is None:
            formula_status = "no_neutral_label_formula"
        elif q in witnesses:
            alias = neutral_formula(published[q])
            if identify(published[q]) != truth:
                formula_status = "published_alias_identity_unverified"
            elif alias != reference:
                formula_status = "published_alias_formula_unverified"
            else:
                formula_status = "verified"
        else:
            formula_status = "verified"
        status[formula_status] += 1
        row = dict(molecule_id=q, lot_witness=q in witnesses, stock_rank=stock[q], formula_status=formula_status)
        for arm, slate in queries[q].items():
            row[arm + "_size"] = len(slate)
            row[arm] = slate.index(reference) + 1 if formula_status == "verified" and reference in slate else 0
        rows.append(row)
    cols = ["molecule_id", "lot_witness", "stock_rank", "formula_status", *ARMS, *(a + "_size" for a in ARMS)]
    csv_path = out / ROWS
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    witnessed = [r for r in rows if r["lot_witness"]]
    recoverable = [r for r in witnessed if not r["stock_rank"]]
    result = dict(
        status="scored", device="CPU", cases=CASES, rows_sha256=digest(csv_path), sources=sources, pins=pins,
        witnessed_cases=len(witnessed), witnessed_stock_misses=len(recoverable), stock_hits=1,
        formula_status=dict(sorted(status.items())),
        groups={"all_labels": summarize(rows), "witnessed": summarize(witnessed),
                "witnessed_stock_misses": summarize(recoverable)},
        scope=("A correct neutral formula makes an independently witnessed LOTS structure reachable only before "
               "any filtering, fingerprint scoring, or ranking losses. Witness overlaps use all 43 previously "
               "audited author-canonical published aliases; unwitnessed cases can still have other serializations. "
               "A pairwise union combines both arms' first k proposals and may use up to 2k distinct formulas. "
               "These are annotated reachability ceilings for the corresponding witnessed cases, with unverified "
               "formulas counted as unconfirmed. No candidate score, leaderboard score, structure, or formula is exported."),
    )
    emit(out / RESULT, result)


def build(out):
    import ast

    common = run_path(str(HERE.parent / "virtual_np" / "build.py"))
    refs = ROOT / "data/references"

    def receipt(name):
        return json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())

    blind = receipt("e180-los-blind-formula-prefix")
    los = receipt("e180-los-membership")
    baseline = receipt("0511-e18057-confirmation")
    if (blind["proposal_status"], los["status"], los["targets_status"], los["scan_status"], baseline["status"]) != (
            "COMPLETE", "AUDITED", "COMPLETE", "COMPLETE", "SCORED"):
        raise ValueError("Use only the completed blind proposal, published-corpus audit, and stock archive")
    pins = dict(
        proposal_seal=blind["proposal_seal_sha256"], proposal_payload=blind["proposal_seal"]["proposal_sha256"],
        membership_result=los["result_sha256"], target_seal=los["targets_seal_sha256"], labels=baseline["labels_sha256"],
        stock_seal=baseline["gpu"]["seal_sha256"], query_manifest=baseline["blind_manifest_sha256"],
    )
    if (los["result"]["targets_seal_sha256"] != pins["target_seal"]
            or los["targets_seal"]["labels_sha256"] != pins["labels"]
            or los["targets_seal"]["stock_seal_sha256"] != pins["stock_seal"]
            or blind["proposal_seal"]["inputs"]["query_manifest"] != pins["query_manifest"]):
        raise ValueError("Local experiment receipts disagree before packaging")
    if any(len(v) != 64 or not all(c in "0123456789abcdef" for c in v) for v in pins.values()):
        raise ValueError("Every experiment input requires its frozen SHA-256")
    sources = dict(proposals=blind["proposal"], membership=los["scan"], targets=los["targets"], labels=baseline["selection"])
    if (sources["proposals"], sources["membership"], sources["targets"], sources["labels"]) != (
            "jiyujia/enveda-075-los-blind-formula-proposals/2", "jiyujia/enveda-075-e180-los-membership/1",
            "jiyujia/enveda-075-e180-los-membership-targets/1", f"jiyujia/{LABELS}/2"):
        raise ValueError("Unexpected frozen notebook versions")
    helper_file = HERE.parent / "formula_fiddle" / "catalog_prior.py"
    helper_text = helper_file.read_text()
    helper_lines = helper_text.splitlines()
    helper_names = {"checked", "digest", "emit", "hill", "mounted"}
    helpers = "\n\n".join("\n".join(helper_lines[
        min([n.lineno] + [d.lineno for d in n.decorator_list]) - 1:n.end_lineno
    ]) for n in ast.parse(helper_text).body if isinstance(n, ast.FunctionDef) and n.name in helper_names)
    values = dict(ARMS=ARMS, CASES=CASES, SPECTRA=SPECTRA, PROPOSAL_FILE=PROPOSAL_FILE, PROPOSAL_SEAL=PROPOSAL_SEAL,
                  CORPUS_ROWS=CORPUS_ROWS, CORPUS_SHA=CORPUS_SHA, REVISION=REVISION, RESULT=RESULT, ROWS=ROWS,
                  CUTOFFS=CUTOFFS, sources=sources, pins=pins)
    definitions = "\n".join(f"{k}={v!r}" for k, v in values.items())
    identity_code = (HERE.parent / "virtual_np" / "c39_request_cache.py").read_bytes()
    code = f"""import json,re,subprocess,sys,tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common["METRIC_BOOTSTRAP"]}
{definitions}
{helpers}
{getsource(heavy)}
{getsource(neutral_formula)}
{getsource(summarize)}
{getsource(grade)}
with tempfile.TemporaryDirectory(prefix='los-formula-reachability-') as directory:
    tmp=Path(directory)
    (tmp/'c39_request_cache.py').write_bytes({identity_code!r})
    sys.path.insert(0,directory)
    grade(tmp,out,sources,pins)
"""
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    competition_sources=[], dataset_sources=[common["WHEEL"] + "/1"],
                    kernel_sources=list(sources.values()))
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
