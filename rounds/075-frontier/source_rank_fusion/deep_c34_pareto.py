"""Reuse same-spectra depth-50 model scores for a first-five-protected C34 reserve slot."""

import argparse
import ast
from collections import Counter
import csv
from hashlib import sha256
import inspect
import json
from math import fsum
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / "virtual_np"
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-deep-c34-pareto"
LABELS = "jiyujia/enveda-075b-external-massbank-202611/1"
LABEL_PIN = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
PREDICTIONS = "deep_c34_predictions.json"
SEAL = "deep_c34_seal.json"
SUMMARY = "deep_c34_result.json"
ROWS = "deep_c34_rows.csv"
ARMS = ("historical", "first_at6", "pareto_at6", "pareto_at25")
POLICY = ("Identical historical ICE/GL spectra, no proxy, E1 < .90. Among literal jointly scored C34 outsiders "
          "in ranks 26–100, require a strict win over at least one original top-five candidate with the same formula "
          "and finite joint scores. Select the largest (dual wins minus dual losses) / peers against all jointly scored "
          "outsiders and eligible original top-five candidates of the same formula; ties use original C34 rank. "
          "Control selects the first C34 qualifier. Insert one candidate at rank six or 25, removing the original rank 25.")


def mounted(root, ref, name):
    slug = ref.split("/")[1]
    path, = (p for p in root.rglob(name) if slug in p.parts)
    return path


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed frozen input: {path.name}")
    return raw


def dominates(left, right):
    return all(a > b for a, b in zip(left, right, strict=True))


def decisions(base, outsiders, joint, same_formula, allowed):
    from collections import defaultdict
    from fractions import Fraction

    anchors, groups = defaultdict(list), defaultdict(list)
    for text in base[:5]:
        f = same_formula(text)
        if f is not None and text in joint:
            anchors[f].append(text)
    for candidate in outsiders:
        f = same_formula(candidate.smiles)
        if f in anchors and candidate.smiles in joint:
            groups[f].append(candidate)

    options = []
    if allowed:
        for f, group in groups.items():
            peers = [joint[s] for s in anchors[f]] + [joint[r.smiles] for r in group]
            for row in group:
                pair = joint[row.smiles]
                if not any(dominates(pair, joint[s]) for s in anchors[f]):
                    continue
                wins = sum(dominates(pair, p) for p in peers)
                losses = sum(dominates(p, pair) for p in peers)
                options.append((row, wins, losses, len(peers) - 1))
    order = sorted(options, key=lambda x: x[0].rank)
    winner = max(order, key=lambda x: Fraction(x[1] - x[2], x[3]), default=None)
    first = order[0] if order else None

    def insert(choice, rank):
        if choice is None:
            return base
        idx = rank - 1
        return base[:idx] + [choice[0].smiles] + base[idx:-1]

    return dict(historical=base, first_at6=insert(first, 6), pareto_at6=insert(winner, 6),
                pareto_at25=insert(winner, 25)), [dict(smiles=r.smiles, depth=r.rank, wins=w, losses=l, peers=p)
                                                 for r, w, l, p in order]


def predict(root, out):
    from rdkit import RDLogger
    from c39_request_cache import identity_function, write_json
    from depth50_inputs import SUPPLEMENT, SUPPLEMENT_PINS, byte_match, supplement_inputs
    import final_native_outsider_mb110 as source
    from outsider_rule import formula

    RDLogger.DisableLog("rdApp.*")
    identity = identity_function()
    paths = source.verified_inputs(root)
    supplement = supplement_inputs(root)
    base, known, ledger, _, _ = source.historical(paths, identity)
    native, _, _ = source.model_archive(paths, base)
    requests, scores, _ = source.model_archive(supplement, base)
    exact = byte_match(paths, supplement, native, requests)
    pool, _ = source.ranked_outsiders(paths, known, identity)
    raw_pc = source.read_json(paths["pc_lists.json"])
    queries = {}
    candidates = Counter()
    for mid, slate in base.items():
        left, right = (scores[model][mid] for model in ("ice", "gl"))
        joint = {s: (x, right[s]) for s, x in left.items() if x is not None and right.get(s) is not None}
        eligible = exact[mid][0] and not ledger[mid][1] and ledger[mid][0] < source.LIBRARY_THRESHOLD
        orders, qualifying = decisions(slate, pool[mid], joint, formula, eligible)
        original = {identity(s) for s in slate}
        seen = known[mid] | {identity(s) for s in raw_pc[mid]["pc"]}
        for arm, order in orders.items():
            keys = {identity(s) for s in order}
            if len(order) != 25 or len(keys) != 25 or None in keys or order[:5] != slate[:5]:
                raise ValueError(f"Candidate budget or protected head differs: {mid}/{arm}")
            if seen & (keys - original) or len(keys - original) > 1:
                raise ValueError(f"Reserve candidate was known or used more than one slot: {mid}/{arm}")
        if any((orders[arm] != slate) != bool(qualifying) for arm in ARMS[1:]):
            raise ValueError("Each action arm must use the same replacement budget")
        deep = [{"smiles": c.smiles, "depth": c.rank, "joint": c.smiles in joint} for c in pool[mid]]
        queries[mid] = dict(orders=orders, qualifying=qualifying, original_source_keys=[list(k) for k in sorted(seen)],
                            c34_outsiders=deep, eligible=eligible)
        candidates.update(outsiders=len(deep), joint=sum(r["joint"] for r in deep),
                          qualifying=len(qualifying), eligible=int(eligible), activated=int(bool(qualifying)),
                          changed_winner=int(orders["first_at6"] != orders["pareto_at6"]))
    if len(queries) != 110:
        raise ValueError("Unexpected archived cohort size")
    result_sha = write_json(out / PREDICTIONS, queries)
    state = dict(status="sealed", independent_label_dependency=False, primary="pareto_at6", policy=POLICY,
                 pairs=len(queries), candidate_slots=2750, fresh_predictor_requests=0,
                 baseline=source.BASE, depth=source.DEPTH, score_cache=SUPPLEMENT,
                 baseline_and_depth_files=source.PINS, cache_files=SUPPLEMENT_PINS,
                 inventory=dict(candidates), prediction_sha256=result_sha)
    write_json(out / SEAL, state)
    print(state["inventory"], flush=True)


def grade(root, out, ref, expected):
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function, write_json

    RDLogger.DisableLog("rdApp.*")
    identity = identity_function()
    path = mounted(root, ref, SEAL)
    seal = json.loads(checked(path, expected))
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["prediction_sha256"]))
    label_path = mounted(root, LABELS, "labels.parquet")
    checked(label_path, LABEL_PIN)
    labels = pq.read_table(label_path, columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    if (seal["status"] != "sealed" or seal["pairs"] != 110 or seal["policy"] != POLICY
            or len(labels) != 110 or {r["molecule_id"] for r in labels} != predictions.keys()):
        raise ValueError("Unbound sealed predictions or cohort")
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identity(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError("Invalid official normalized identity")
        p = predictions[mid]
        in_sources = any(k[0] == truth[0] and tuple(tuple(v) for v in k[1]) == truth[1] for k in p["original_source_keys"])
        candidate = next((r for r in p["c34_outsiders"] if identity(r["smiles"]) == truth), None)
        reaches_gate = bool(candidate and candidate["joint"] and p["eligible"])
        qualifying = any(identity(r["smiles"]) == truth for r in p["qualifying"])
        ranks = {arm: next((i for i, s in enumerate(p["orders"][arm], 1) if identity(s) == truth), 0) for arm in ARMS}
        rows.append(dict(molecule_id=mid, in_original_source_union=in_sources,
                         c34_tail_truth_rank=candidate["depth"] if candidate else 0,
                         truth_joint_gate=reaches_gate, truth_qualifying=qualifying, **ranks))

    def stats(arm):
        values = [r[arm] for r in rows]
        rr = [1 / r for r in values if r]
        return dict(mrr25=fsum(rr) / len(values), top1=values.count(1), top5=sum(0 < r <= 5 for r in values),
                    top25=len(rr), gained=[r["molecule_id"] for r in rows if not r["historical"] and r[arm]],
                    lost=[r["molecule_id"] for r in rows if r["historical"] and not r[arm]])

    file = out / ROWS
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    misses = [r for r in rows if not r["in_original_source_union"]]
    summary = dict(status="scored", prediction_seal_sha256=expected, labels_sha256=LABEL_PIN, cases=len(rows),
                   rows_sha256=sha256(file.read_bytes()).hexdigest(), primary=seal["primary"], metrics={a: stats(a) for a in ARMS},
                   all_source_misses=dict(queries=len(misses), truth_in_deep_c34=sum(bool(r["c34_tail_truth_rank"]) for r in misses),
                                          truth_with_joint_scores=sum(r["truth_joint_gate"] for r in misses),
                                          truth_qualified=sum(r["truth_qualifying"] for r in misses)),
                   inventory=seal["inventory"], scope="Historical MassBank, earlier source configuration. Primary retains the first five; same C34 universe and zero new requests for all arms.")
    write_json(out / SUMMARY, summary)
    print(summary["metrics"], summary["all_source_misses"], flush=True)


def build(stage, out, seal_pin, version):
    sys.path.insert(0, str(VIRTUAL))
    from build import IMAGE, METRIC_BOOTSTRAP, WHEEL, pack

    def functions(source, names):
        nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
        return "\n\n".join(ast.get_source_segment(source, nodes[name]) for name in names)

    def literals(source, names):
        values = {n.targets[0].id: n.value for n in ast.parse(source).body
                  if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
        return [ast.literal_eval(values[name]) for name in names]

    exports = ("POLICY", "ARMS", "ROWS", "SUMMARY", "SEAL", "PREDICTIONS", "LABELS", "LABEL_PIN")
    settings = "\n".join(f"{key}={globals()[key]!r}" for key in exports)
    modules = {"c39_request_cache.py": (VIRTUAL / "c39_request_cache.py").read_text()}
    funcs = (mounted, checked, grade)
    if stage == "predict":
        stock = (VIRTUAL / "final_native_outsider_mb110.py").read_text()
        archive = (VIRTUAL / "build_final_native_outsider_mb110_depth50.py").read_text()
        np_source = (VIRTUAL / "build_final_native_outsider_np60.py").read_text()
        base, depth = literals(stock, ("BASE", "DEPTH"))
        supplement, pins = literals(archive, ("SUPPLEMENT", "SUPPLEMENT_PINS"))
        reference = (VIRTUAL / "final_native_top5.py").read_text()
        node, = (n for n in ast.parse(reference).body if isinstance(n, ast.FunctionDef) and n.name == "formula")
        formula = "\n".join(reference.splitlines()[node.decorator_list[0].lineno - 1:node.end_lineno])
        modules["outsider_rule.py"] = ("from functools import lru_cache\nfrom rdkit import Chem\n"
                                      "from rdkit.Chem.rdMolDescriptors import CalcMolFormula\n" + formula + "\n"
                                      + functions(np_source, ("replace_at_rank",)))
        modules["final_native_outsider_mb110.py"] = stock
        modules["depth50_inputs.py"] = ("from hashlib import file_digest, sha256\nimport json\nfrom pathlib import PurePosixPath\n"
            f"SUPPLEMENT={supplement!r}\nSUPPLEMENT_PINS={pins!r}\n"
            + functions(archive, ("supplement_inputs", "spectral_array_bytes", "byte_match")))
        funcs = (dominates, decisions, predict)
        sources, slug, entry = [base, depth, supplement], SLUG, "predict(inputs,out)"
    else:
        if not seal_pin or len(seal_pin) != 64:
            raise ValueError("Pin the actual completed prediction seal before building the independent scorer")
        reference = f"{OWNER}/{SLUG}/{version}"
        sources, slug, entry = [reference, LABELS], SLUG + "-score", f"grade(inputs,out,{reference!r},{seal_pin!r})"
    for key, value in modules.items():
        compile(value, key, "exec")
    payload = {key: pack(value.encode()) for key, value in modules.items()}
    body = "\n\n".join(inspect.getsource(f) for f in funcs)
    code = f"""import base64,csv,json,subprocess,sys,tempfile,zlib
from collections import Counter
from hashlib import sha256
from math import fsum
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{METRIC_BOOTSTRAP}
{settings}
{body}
with tempfile.TemporaryDirectory(prefix='deep-c34-') as directory:
    scratch=Path(directory)
    for name,(data,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(data))
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(name)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,directory)
    {entry}
"""
    compile(code, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, language="python", code_file="run.py", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=sources,
                dataset_sources=[WHEEL], competition_sources=[], docker_image=IMAGE)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "score"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seal", dest="seal_pin")
    cli.add_argument("--version", type=int, default=1)
    build(**vars(cli.parse_args()))
