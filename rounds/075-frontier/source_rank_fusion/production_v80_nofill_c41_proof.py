"""Replay the candidate notebook's exact VT rule and final C41 cell on blind archives."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from production_v80_nofill_c41 import vt_rule
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-v80-nofill-c41-candidate-runtime"
RESULT = "v80_nofill_c41_production_parity.json"
TREATMENT = "v80_nofill_c41_production_receipt.json"


def proof(out, reference, factorial_pin, final, previous_pin, rule, stock_rule, panels, embedded):
    from csv import DictReader, writer
    from time import monotonic, time
    from unittest.mock import patch

    forced_elapsed = 700.0
    remaining = 1200.0

    seal_path = mounted(reference.split("/")[1], "vt_c41_factorial_seal.json")
    seal = checked(seal_path, factorial_pin)
    expected = checked(seal_path.with_name("vt_c41_factorial_predictions.json"), seal["prediction_sha256"])
    report = {}
    for cohort in ("np60", "mb110"):
        count = seal["cases"][cohort]
        cfg = panels[cohort]
        if cohort == "np60":
            vt_path = mounted(cfg["vt"].split("/")[1], "vt_fill_seal.json")
            vt = checked(vt_path, cfg["vt_seal"])
            rankings = checked(vt_path.with_name("vt_fill_rankings.json"), vt["ranks_sha256"])
            ground = mounted(cfg["gpu"].split("/")[1], "vt_lists.json")
            raw_scores = checked(ground, cfg["vt_list_sha"])
            c41 = checked(ground.with_name("e004_candidate_inputs.json"), cfg["c41_input_sha"])["pubchem"]
        else:
            rankings = embedded["rankings"]
            raw_scores = embedded["vt_lists"]
            c41 = embedded["c41"]
        published = expected[cohort]
        if len(published) != count or not (set(published) == set(rankings) == set(raw_scores) == set(c41)):
            raise ValueError("The blind replay and production inputs do not share a query roster")
        no_fill = {}
        score_insertions = 0
        for mid, row in rankings.items():
            before = row["before"]
            old = merge(before, raw_scores[mid], stock_rule) if row["vt_enabled"] else before
            new = merge(before, raw_scores[mid], rule) if row["vt_enabled"] else before
            if (old != row["stock"] or old != published[mid]["stock"] or new != row["no_fill"]
                    or new != published[mid]["no_fill"] or len(new) != len(old)
                    or not 1 <= len(new) <= 25 or len(set(new)-set(before)) > 1):
                raise ValueError(f"VT rule is not equivalent on {cohort} {mid}")
            no_fill[mid] = new
            score_insertions += new != before

        submission = out / "submission.csv"
        evidence = out / "e004_candidate_inputs.json"
        execution = out / "v43_execution_receipt.json"
        receipt = out / TREATMENT
        with submission.open("w", newline="", encoding="utf-8") as stream:
            table = writer(stream, lineterminator="\n")
            table.writerow(["molecule_id", "smiles"])
            table.writerows((q, ";".join(p)) for q, p in no_fill.items())
        evidence.write_text(json.dumps({"pubchem": c41}))
        # Reconstruct the production receipt fields consumed by the final cell from the real blind roster.
        execution.write_text(json.dumps({"processed_ids": list(no_fill), "scoring_rerun": True}))
        before_bytes = submission.read_bytes()
        before_csv = sha256(before_bytes).hexdigest()
        try:
            code = compile(final, "candidate-original-final-cell", "exec")
            exec(code, {"NB_T0": time() - 9 * 3600})
            timeout = json.loads(receipt.read_bytes())
            if timeout["status"] != "time_budget_kept_no_fill" or digest(submission) != before_csv:
                raise ValueError("The real final cell's expired-budget path changed the VT file")

            # Consume more than the previous 600 s allowance on the monotonic clock while staying
            # within the effective 1200 s deadline derived from the competition timer.
            started = monotonic()
            first = True

            def elapsed():
                nonlocal first
                if first:
                    first = False
                    return monotonic() - started
                return forced_elapsed + monotonic() - started

            with patch("time.monotonic", new=elapsed):
                exec(code, {"NB_T0": time() - (9 * 3600 - 120 - remaining)})
            physical_seconds = round(monotonic() - started, 3)
            result = json.loads(receipt.read_bytes())
            with submission.open(newline="", encoding="utf-8") as stream:
                achieved = {r["molecule_id"]: r["smiles"].split(";") for r in DictReader(stream)}
            if (result["status"] != "applied" or result["new_model_requests"] != 0
                    or result["input_sha256"] != before_csv or result["output_sha256"] != digest(submission)
                    or result["rows"] != count or result["processed"] != count or list(achieved) != list(no_fill)
                    or any(s != published[q]["joint"] for q, s in achieved.items())):
                raise ValueError(f"The exact candidate final cell does not reproduce the joint arm for {cohort}")

            report[cohort] = dict(cases=count, stock_vt_exact=count, no_fill_exact=count, joint_exact=count,
                                  score_insertions=score_insertions, deadline_check_unchanged=True,
                                  extended_budget_applied=result["seconds"] >= forced_elapsed,
                                  physical_seconds=physical_seconds, **result)
        finally:
            for path in (submission, evidence, execution, receipt):
                path.unlink(missing_ok=True)
    emit(out / RESULT, dict(status="verified", factorial_ref=reference, factorial_seal_sha256=factorial_pin,
                            final_cell_sha256=sha256(final.encode()).hexdigest(), previous_final_cell_sha256=previous_pin,
                            forced_elapsed_seconds=forced_elapsed, remaining_session_budget_seconds=remaining,
                            vt_rule=rule, panels=report,
                            scope="Exact runtime VT merge at archived eligibility and exact production C41 final cell. "
                                  "Replay receipt coverage reconstructed from the frozen roster. No labels, raw spectrum "
                                  "scoring, GPU job, or competition submission."))


def build(candidate, previous, donor, mb110, out):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    original_merge = run_path(str(HERE.parent / "vt_fill/build.py"))["auth_merge"](donor).decode()
    source = json.loads((REFS / "075-v80-vt-c41-factorial-2026-11-28.json").read_bytes())
    bindings = source["prediction_seal"]["pins"]
    fill = json.loads((REFS / "075-vt-fill-2026-11-28.json").read_bytes())["cohorts"]
    traces = {q: json.loads((REFS / f"075-{q}-real-stage-replay-2026-11-28.json").read_bytes())["result"]["blind"]
              for q in bindings}
    notebook = (candidate / "experiment.ipynb").read_bytes()
    receipt = json.loads((candidate / "candidate_seal.json").read_bytes())
    new_book = json.loads(notebook)
    cells = new_book["cells"]
    final = "".join(cells[-1]["source"])
    previous_notebook = (previous / "experiment.ipynb").read_bytes()
    previous_book = json.loads(previous_notebook)
    previous_receipt = json.loads((previous / "candidate_seal.json").read_bytes())
    previous_final = "".join(previous_book["cells"][-1]["source"])
    previous_pin = sha256(previous_final.encode()).hexdigest()
    old = "    budget = 600.0\n"
    new = "    budget = 2400.0\n"
    old_bytes = json.dumps(old)[1:-1].encode()
    new_bytes = json.dumps(new)[1:-1].encode()
    if (sha256(previous_notebook).hexdigest() != previous_receipt["notebook_sha256"]
            or previous_pin != previous_receipt["final_cell_sha256"] or previous_final.count(old) != 1
            or previous_final.replace(old, new) != final
            or previous_notebook.count(old_bytes) != 1 or previous_notebook.replace(old_bytes, new_bytes) != notebook
            or (previous / "kernel-metadata.json").read_bytes() != (candidate / "kernel-metadata.json").read_bytes()):
        raise ValueError("The budget revision changed production behavior besides the stage time limit")
    previous_book["cells"][-1]["source"] = cells[-1]["source"]
    if previous_book != new_book:
        raise ValueError("Some notebook changes are outside the single time-limit edit")
    rule = vt_rule("".join(cells[-2]["source"]))
    stock_rule = vt_rule("".join(json.loads(donor.read_bytes())["cells"][-1]["source"]))
    if (source["status"] != "SCORED" or sha256(notebook).hexdigest() != receipt["notebook_sha256"]
            or sha256(final.encode()).hexdigest() != receipt["final_cell_sha256"]
            or rule != {k: v for k, v in stock_rule.items() if k != "fill"}):
        raise ValueError("The candidate and the actual scored factorial are not the bound treatment")

    def read(name, pin):
        raw = (mb110 / name).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"The historical MB110 asset differs: {name}")
        return json.loads(raw)

    b = fill["mb110"]["replay"]["receipt"]
    ranks = read("vt_fill_rankings.json", b["ranks_sha256"])
    scores = read("vt_lists.json", b["input_sha256"]["vt_lists.json"])
    trace = read("real_stage_predictions.json", traces["mb110"]["prediction_sha256"])
    embedded = dict(rankings={q: {k: r[k] for k in ("before", "stock", "no_fill", "vt_enabled")} for q, r in ranks.items()},
                    vt_lists={q: {k: r.get(k) for k in ("smiles", "keys", "s", "tower_keys", "tower_fz", "fz_sd", "fz_mean")} for q, r in scores.items()},
                    c41={q: {"pc": r["slates"]["pc"]} for q, r in trace.items()})
    panels = {q: dict(vt=b["vt"]["ref"], vt_seal=b["vt"]["seal"], gpu=b["gpu_ref"],
                      vt_list_sha=fill[q]["replay"]["receipt"]["input_sha256"]["vt_lists.json"],
                      c41_input_sha=traces[q]["source_files"]["e004_candidate_inputs.json"])
              for q, b in bindings.items()}
    packed = common["pack"](json.dumps(embedded, separators=(",", ":")).encode())
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    prelude = ("import base64,json,subprocess,sys,zlib\nfrom hashlib import sha256\nfrom pathlib import Path\n"
               "inputs=Path('/kaggle/input');out=Path('/kaggle/working')")
    main = f'''packed,pin={packed!r}
data=zlib.decompress(base64.b64decode(packed))
if sha256(data).hexdigest()!=pin:raise ValueError('MB110 packed archive changed')
proof(out,{source['prediction']!r},{source['prediction_seal_sha256']!r},{final!r},{previous_pin!r},{rule!r},{stock_rule!r},{panels!r},json.loads(data))'''
    script = "\n\n".join((prelude, common["METRIC_BOOTSTRAP"], f"RESULT={RESULT!r}\nTREATMENT={TREATMENT!r}",
                           helpers, original_merge, getsource(proof), main))
    compile(script, SLUG, "exec")
    if len(script.encode()) >= 1_000_000:
        raise ValueError("Parity script exceeds the Kaggle source budget")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(script)
    meta = dict(id=f"jiyujia/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[source["prediction"], panels["np60"]["vt"], panels["np60"]["gpu"]],
                dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(script.encode()).hexdigest(), runtime_bytes=len(script.encode()),
                previous_final_cell_sha256=previous_pin, input_pins=panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "previous", "donor", "mb110", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
