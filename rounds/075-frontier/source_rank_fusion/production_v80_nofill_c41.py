"""Build the v80 candidate with score-only VT and fixed-position C41 fusion."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from production import BASE_SHA, META_SHA, build_candidate, definition
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-v80-nofill-c41-candidate"
CELL_ID = "v80-nofill-c41"
UPSTREAM = "koushikrudra/lb-0-511-casmi-v80/1"
STOCK_REF = 59042751
VT_FILL = ", 'fill': [3, 8]"
OLD_COMMENT = "one score insert per molecule, the rest go to the fill block"
NEW_COMMENT = "at most one score insert per molecule; no bulk fill"


def apply_v80_fixed_c41(work, notebook_started=None):
    import csv
    from io import StringIO
    from time import monotonic, time

    input_path = work / "submission.csv"
    candidate_path = work / "e004_candidate_inputs.json"
    raw = input_path.read_bytes()
    reader = csv.DictReader(StringIO(raw.decode("utf-8")))
    if reader.fieldnames != ["molecule_id", "smiles"]:
        raise ValueError("Unexpected submission schema")
    rows = list(reader)
    mids = [row["molecule_id"] for row in rows]
    evidence = json.loads(candidate_path.read_bytes())["pubchem"]
    execution = json.loads((work / "v43_execution_receipt.json").read_bytes())
    original_processed = execution["processed_ids"]
    processed = set(original_processed)
    if (not rows or not all(mids) or len(mids) != len(set(mids)) or not processed
            or len(processed) != len(original_processed) or processed != set(evidence)
            or not processed <= set(mids) or execution.get("scoring_rerun") and processed != set(mids)):
        raise ValueError("The submission and its frozen C41 query coverage differ")

    budget = 2400.0
    if notebook_started is not None:
        budget = min(budget, 9 * 3600 - 120 - (time() - notebook_started))
    start = monotonic()
    identify = identity_function()
    changed = changed_heads = new_members = unresolved = 0
    status = "applied"
    for row in rows:
        if monotonic() - start >= budget:
            status = "time_budget_kept_no_fill"
            break
        old = row["smiles"].split(";")
        if not 1 <= len(old) <= 25 or not all(old):
            raise ValueError("Invalid incoming VT list")
        mid = row["molecule_id"]
        if mid not in processed:
            continue
        pc = evidence[mid].get("pc", [])
        if not isinstance(pc, list) or len(pc) > 25 or any(not isinstance(s, str) or not s or ";" in s for s in pc):
            raise ValueError("Invalid C41 list")
        if not pc:
            continue
        base = list(map(identify, old))
        if None in base or len(set(base)) != len(base):
            unresolved += 1
            continue
        new = consensus_allocation(old, dict(enumerate(pc, 1)), identify)
        keys = list(map(identify, new))
        allowed = {identify(s) for s in pc} - {None}
        if (len(new) != len(old) or None in keys or len(set(keys)) != len(new)
                or any(s != t and (a not in allowed or b not in allowed)
                       for s, t, a, b in zip(old, new, base, keys, strict=True))):
            raise ValueError("The C41 stage changed an ineligible slot or the candidate budget")
        if new != old:
            changed += 1
            changed_heads += new[0] != old[0]
            new_members += len(set(keys) - set(base))
            row["smiles"] = ";".join(new)

    if monotonic() - start >= budget:
        status = "time_budget_kept_no_fill"
    if status == "applied" and changed:
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = output.getvalue().encode("utf-8")
        if input_path.read_bytes() != raw:
            raise RuntimeError("Submission changed during the C41 stage")
        temporary = input_path.with_name("submission.v80_c41.tmp")
        with temporary.open("xb") as stream:
            stream.write(payload)
        if monotonic() - start >= budget:
            temporary.unlink()
            status = "time_budget_kept_no_fill"
        else:
            temporary.replace(input_path)
    if status != "applied":
        changed = changed_heads = new_members = 0
    receipt = dict(status=status, rows=len(rows), processed=len(processed), changed_queries=changed,
                   changed_heads=changed_heads, new_members=new_members, unresolved_original=unresolved,
                   input_sha256=sha256(raw).hexdigest(), output_sha256=sha256(input_path.read_bytes()).hexdigest(),
                   new_model_requests=0, seconds=round(monotonic()-start, 3))
    (work / "v80_nofill_c41_production_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)


def vt_rule(source):
    node, = (n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "VT_RULE" for t in n.targets))
    return ast.literal_eval(node.value)


def final_source():
    definitions = [definition(HERE.parent / "virtual_np/c39_request_cache.py", "identity_function"),
                   definition(HERE / "pc_positions.py", "consensus_allocation"),
                   definition(Path(__file__), "apply_v80_fixed_c41")]
    imports = ("from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
               "import json\nfrom pathlib import Path")
    return "\n\n".join([imports, *definitions,
                        "apply_v80_fixed_c41(Path('/kaggle/working'), globals().get('NB_T0'))"]) + "\n"


def build(source, metadata, out, owner="jiyujia"):
    final = final_source()
    original = json.loads(source.read_bytes())
    original_meta = json.loads(metadata.read_bytes())
    build_candidate(source, metadata, out, owner, SLUG, CELL_ID, final)
    path = out / "experiment.ipynb"
    book = json.loads(path.read_bytes())
    original_cell = "".join(original["cells"][-1]["source"])
    previous_rule = vt_rule(original_cell)
    if previous_rule.pop("fill") != [3, 8] or previous_rule["mode"] != "score" or previous_rule["kmax"] != 1:
        raise ValueError("The public VT-score settings differ from the audited reference")
    new_cell = replace_once(replace_once(original_cell, VT_FILL, ""), OLD_COMMENT, NEW_COMMENT)
    if vt_rule(new_cell) != previous_rule:
        raise ValueError("The patched cell changed a VT rule besides fill")
    book["cells"][-2]["source"] = new_cell.splitlines(keepends=True)
    compile(new_cell, SLUG + ":vt", "exec")
    before = ["".join(c["source"]) for c in original["cells"]]
    after = ["".join(c["source"]) for c in book["cells"]]
    changed = [i for i, (a, b) in enumerate(zip(before, after[:-1])) if a != b]
    if (len(after) != len(before) + 1 or changed != [0, len(before)-1]
            or after[0] != before[0].replace("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'") or after[-1] != final):
        raise ValueError("Unexpected source changes in the public scoring notebook")
    meta_path = out / "kernel-metadata.json"
    current = json.loads(meta_path.read_bytes())
    expected = {k: v for k, v in original_meta.items() if k != "id_no"}
    expected.update(id=f"{owner}/{SLUG}", title=SLUG, code_file="experiment.ipynb", is_private=True)
    if current != expected:
        raise ValueError("Candidate mounts or runtime differ from the public reference")
    payload = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if len(payload) >= 1_000_000:
        raise ValueError("Notebook source exceeds the observed Kaggle limit")
    path.write_bytes(payload)
    record = dict(status="PACKAGED", candidate=f"{owner}/{SLUG}", upstream=UPSTREAM, upstream_sha256=BASE_SHA,
                  upstream_metadata_sha256=META_SHA, official_control=STOCK_REF, official_control_score="0.511",
                  notebook_sha256=sha256(payload).hexdigest(), metadata_sha256=sha256(meta_path.read_bytes()).hexdigest(),
                  final_cell_sha256=sha256(final.encode()).hexdigest(), vt_rule=previous_rule,
                  original_cells=len(before), unchanged_original_code_cells=len(before)-2,
                  changed_original_cells=[0, len(before)-1], new_model_requests=0,
                  private=True, machine_shape=current["machine_shape"], competition_submission=False)
    (out / "candidate_seal.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "metadata", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--owner", default="jiyujia")
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
