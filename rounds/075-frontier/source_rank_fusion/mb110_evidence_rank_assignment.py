"""Stage a blind MB110 ablation of the published EvidenceRank peak assignment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-evidence-rank-assignment"
UPSTREAM = "jiyujia/enveda-075-npx-vt-c41-joint/1"
UPSTREAM_SEAL = "npx_vt_c41_joint_seal.json"
UPSTREAM_PRED = "npx_vt_c41_joint_predictions.json"
SEAL = "evidence_rank_assignment_seal.json"
PREDICTIONS = "evidence_rank_assignment_predictions.json"
RESULT = "evidence_rank_assignment_result.json"
ROWS = "evidence_rank_assignment_rows.csv"
CASES = 110
AUTHOR = {
    "repository": "https://github.com/huaqiyao/MS2forge",
    "commit": "e244a511cb23bb453fbcb033679e8b41026b93cd",
    "rerank/features.py": "c82b048c692fdefdcfaefacc2f989954ccac022d6ea7ee6f59595f77c1c8bc26",
    "LICENSE": "f4b17e85b218f2504c31d3ed10d97f74659d32ed43e610ae944dd62685b31f52",
}
LIMITS = dict(peaks=30, single=48, double=12, ring=8, ions=256)
OFFSETS = {"": 0., "_minus": -.035, "_plus": .035}
METHODS = ("independent", "unique", "unique_competition")
ARMS = ("original", *(method + suffix for method in METHODS for suffix in OFFSETS))
POLICY = {
    "scope": "Development cohort; archived MB110 v4 joint order and original protection",
    "eligibility": "Exactly five distinct official identities of the same molecular formula in the original top five; neutral connected CHNOPS/F/Cl/Br candidates; recorded positive [M+H]+ scans within 10 ppm or 5 mDa of the shared theoretical precursor",
    "scans": "Positive finite measured peaks from 20 Da through precursor minus 1.5 Da; exact m/z duplicates keep the highest intensity; require six peaks; use up to 30 ranked by intensity and then m/z; deduplicate identical measured spectra and average scans equally",
    "hypotheses": "Pinned author single, double and paired ring cuts; measured precursor and author protonated direct ions or fragment neutral losses; omit elemental-count-only common losses before the cap",
    "graph": "Pinned author match windows max(10 mDa, 20 ppm) and edge weights; compute each candidate/scan/control graph once and reuse it for all methods",
    "controls": "Real and every selected fragment peak shifted together by minus or plus 35 mDa; identical peak weights, selected indices, recorded precursor, candidates, and ion hypotheses",
    "methods": "Independent best edge per peak allows hypothesis reuse; author greedy unique restricts each hypothesis to one peak; unique_competition also uses the author ambiguity term",
    "score": "Published standalone evidence score using matched peak intensity, top-20 intensity, weighted edges, matched prior, assignment conflict loss and top-10 unexplained intensity; only unique_competition subtracts the author peak competition penalty",
    "promotion": "Swap only the initial first place with the mean winner, with strict preference in each scan, a mean gap of at least 0.12 evidence-score units, and at least two assigned peaks in a scan; all arms use the same gate",
    "limits": LIMITS,
    "author_source": AUTHOR,
}


def usable_scans(scans, parent):
    seen = set()
    for scan in scans:
        if (str(scan["adduct"]).strip() not in {"[M+H]+", "[M+H]1+"}
                or not str(scan["ionization_mode"]).lower().startswith("pos")):
            continue
        precursor = scan["precursor_mz"]
        if not math.isfinite(precursor) or abs(precursor - parent) > max(.005, parent * 10e-6):
            continue
        peaks = {}
        for mz, intensity in zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True):
            if 20 <= mz <= precursor - 1.5 and math.isfinite(intensity) and intensity > 0:
                peaks[mz] = max(peaks.get(mz, 0.), intensity)
        selected = tuple(sorted(peaks.items(), key=lambda pair: (-pair[1], pair[0]))[:LIMITS["peaks"]])
        key = (precursor, selected)
        if len(selected) >= 6 and key not in seen:
            seen.add(key)
            yield key


def graph_scores(peaks, hypotheses):
    from author_evidence_rank import assign_edges, compatible_edges

    edges, peak_degrees, hypothesis_degrees = compatible_edges(peaks, hypotheses, 20., .010)
    by_peak = defaultdict(list)
    for edge in edges:
        by_peak[edge.peak_index].append(edge)
    independent = [options[0] for options in by_peak.values()]
    unique = assign_edges(edges)
    total = sum(intensity for _, intensity in peaks)
    top10 = sum(intensity for _, intensity in peaks[:10])
    top20 = sum(intensity for _, intensity in peaks[:20])
    compatible_intensity = sum(peaks[index][1] for index in by_peak)

    def physical_score(assignment):
        indices = [edge.peak_index for edge in assignment]
        assigned_intensity = sum(peaks[index][1] for index in indices)
        assigned_top10 = sum(peaks[index][1] for index in indices if index < 10)
        assigned_top20 = sum(peaks[index][1] for index in indices if index < 20)
        weighted = sum(edge.score for edge in assignment) / len(peaks)
        prior = sum(hypotheses[edge.hypothesis_index].prior for edge in assignment) / max(len(assignment), 1)
        conflict = max(0., compatible_intensity - assigned_intensity) / total
        return (1.5 * (assigned_intensity / total) + .8 * (assigned_top20 / top20)
                + .5 * weighted + .2 * prior - .8 * conflict
                - .5 * max(0., 1. - assigned_top10 / top10))

    competition = sum(
        peaks[index][1] * (1. - options[0].score / max(sum(edge.score for edge in options), 1e-12))
        for index, options in by_peak.items() if len(options) > 1
    ) / total
    unique_score = physical_score(unique)
    values = (physical_score(independent), unique_score, unique_score - .6 * competition)
    counts = (len(independent), len(unique), len(unique))
    reassigned = {edge.peak_index: edge.hypothesis_index for edge in independent} != {
        edge.peak_index: edge.hypothesis_index for edge in unique
    }
    audit = dict(edges=len(edges), ambiguous_peaks=sum(degree > 1 for degree in peak_degrees),
                 reused_hypotheses=sum(degree > 1 for degree in hypothesis_degrees),
                 lost_peaks=len(independent) - len(unique), reassigned=int(reassigned), competition=competition)
    return values, counts, audit, {(edge.peak_index, edge.hypothesis_index) for edge in edges}


def rerank(slate, scans, protected, identify):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    from author_evidence_rank import fragment_hypotheses, ion_hypotheses

    orders = dict.fromkeys(ARMS, slate)
    if protected:
        return orders, dict(status="v4_protected")
    if len(slate) < 5:
        return orders, dict(status="fewer_than_five_slots")
    ids = [identify(smiles) for smiles in slate[:5]]
    if None in ids or len(set(ids)) != 5:
        return orders, dict(status="fewer_than_five_official_identities")
    mols = [Chem.MolFromSmiles(smiles) for smiles in slate[:5]]
    if len({CalcMolFormula(mol) for mol in mols}) != 1:
        return orders, dict(status="not_five_same_formula")
    if any(len(Chem.GetMolFrags(mol)) != 1 or any(
        atom.GetFormalCharge() or atom.GetIsotope() or atom.GetNumRadicalElectrons()
        or atom.GetSymbol() not in ELEMENT_MASS or atom.GetSymbol() == "H" for atom in mol.GetAtoms()
    ) for mol in mols):
        return orders, dict(status="unsupported_chemistry")
    parent = CalcExactMolWt(mols[0]) + PROTON
    measured = list(usable_scans(scans, parent))
    if not measured:
        return orders, dict(status="no_eligible_scan")

    fragments = [fragment_hypotheses(Chem.MolToSmiles(mol), LIMITS["single"], LIMITS["double"],
                                     LIMITS["ring"])[1] for mol in mols]
    scores = np.zeros((len(OFFSETS), len(METHODS), len(measured), len(mols)))
    hits = np.zeros(scores.shape, dtype=int)
    audit = {suffix or "real": Counter() for suffix in OFFSETS}
    for scan_idx, (precursor, peaks) in enumerate(measured):
        shifted = [tuple((mz + offset, intensity) for mz, intensity in peaks) for offset in OFFSETS.values()]
        for candidate_idx, records in enumerate(fragments):
            hypotheses = ion_hypotheses(precursor, "[M+H]+", records, (), LIMITS["ions"])
            real_edges = set()
            for offset_idx, (suffix, moved) in enumerate(zip(OFFSETS, shifted, strict=True)):
                values, counts, diagnostics, edges = graph_scores(moved, hypotheses)
                scores[offset_idx, :, scan_idx, candidate_idx] = values
                hits[offset_idx, :, scan_idx, candidate_idx] = counts
                stats = audit[suffix or "real"]
                stats.update(diagnostics)
                stats["graphs"] += 1
                stats["ion_hypotheses"] += len(hypotheses)
                if offset_idx == 0:
                    real_edges = edges
                else:
                    stats["shared_edges_with_real"] += len(real_edges & edges)

    decisions = {}
    for offset_idx, suffix in enumerate(OFFSETS):
        for method_idx, method in enumerate(METHODS):
            arm = method + suffix
            matrix = scores[offset_idx, method_idx]
            winner = int(np.argmax(matrix.mean(axis=0)))
            gaps = matrix[:, winner] - np.max(np.delete(matrix, winner, axis=1), axis=1)
            max_hits = int(hits[offset_idx, method_idx, :, winner].max())
            eligible = bool(gaps.mean() >= .12 and np.all(gaps > 0) and max_hits >= 2)
            if eligible and winner:
                order = slate.copy()
                order[0], order[winner] = order[winner], order[0]
                orders[arm] = order
            decisions[arm] = dict(position=winner + 1, eligible=eligible, mean_gap=float(gaps.mean()),
                                  min_gap=float(gaps.min()), max_hits=max_hits)
    return orders, dict(status="scored", scans=len(measured), fragments=list(map(len, fragments)),
                        graphs=audit, decisions=decisions)


def grade(tmp, out, prediction_ref, seal_pin, label_pin, control_pin, upstream_pin):
    import pyarrow.parquet as pq

    path = mounted(prediction_ref.split("/")[1], SEAL)
    seal = json.loads(payload(path, seal_pin))
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["cohort"] != "mb110"
            or seal["upstream_seal"] != upstream_pin or seal["policy"] != POLICY or seal["new_model_requests"] != 0):
        raise ValueError("Unexpected blind prediction contract")
    body = json.loads(payload(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    rankings, audit = body["rankings"], body["audit"]
    read = csv.DictReader(payload(tmp / "controls.csv", control_pin).decode().splitlines())
    controls = {row["molecule_id"]: (int(row["joint"]), row["protected"] == "True")
                for row in read if row["panel"] == "mb110"}
    labels = tmp / "labels.parquet"
    payload(labels, label_pin)
    known = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold", "source"]).to_pylist()
    if (len(known) != CASES or not {row["molecule_id"] for row in known}
            == controls.keys() == rankings.keys() == audit.keys()):
        raise ValueError("The independently scored roster differs")
    identify = identity_function()
    rows = []
    for label in known:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError(f"Metric identity mismatch at {mid}")
        choices, event = rankings[mid], audit[mid]
        prior_rank, protected = controls[mid]
        if set(choices) != set(ARMS) or protected != (event["status"] == "v4_protected"):
            raise ValueError(f"Prediction arms or protection differ at {mid}")
        original = choices["original"]
        row = dict(molecule_id=mid, scaffold=label["scaffold"], source=label["source"],
                   eligibility=event["status"], scans=event.get("scans", 0))
        for arm, order in choices.items():
            changed = [i for i, (old, new) in enumerate(zip(original, order, strict=True)) if old != new]
            if changed and (event["status"] != "scored" or len(changed) != 2 or changed[0] != 0 or changed[1] >= 5
                            or order[changed[1]] != original[0] or order[0] != original[changed[1]]):
                raise ValueError(f"Prediction violates the fixed swap budget at {mid}")
            row[arm] = next((i for i, smiles in enumerate(order, 1) if identify(smiles) == truth), 0)
            row["changed_" + arm] = bool(changed)
        if row["original"] != prior_rank:
            raise ValueError(f"Could not reproduce the independently scored v4 truth rank at {mid}")
        rows.append(row)

    csv_path = out / ROWS
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible = [row for row in rows if row["eligibility"] == "scored"]
    comparisons = {(method, method + suffix) for method in METHODS for suffix in ("_minus", "_plus")}
    comparisons.update((method + suffix, baseline + suffix) for suffix in OFFSETS
                       for method, baseline in (("unique", "independent"), ("unique_competition", "unique")))
    graphs = {}
    for suffix in OFFSETS:
        graph = Counter()
        name = suffix or "real"
        for event in audit.values():
            if event["status"] == "scored":
                graph.update(event["graphs"][name])
        graphs[name] = graph
    dump(out / RESULT, dict(
        status="scored", cases=CASES, prediction_seal_sha256=seal_pin, label_sha256=label_pin,
        independent_control_sha256=control_pin, rows_sha256=sha256(csv_path.read_bytes()).hexdigest(),
        policy=POLICY, applicability=seal["applicability"], paired_eligible=len(eligible),
        metrics={arm: summary(rows, arm, "original") for arm in ARMS},
        eligible_metrics={arm: summary(eligible, arm, "original") for arm in ARMS} if eligible else {},
        paired={f"{arm}_vs_{base}": summary(eligible, arm, base)
                for arm, base in sorted(comparisons)} if eligible else {},
        actions={arm: sum(row["changed_" + arm] for row in rows) for arm in ARMS}, graphs=graphs))


def build(args):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    _, _, folder, query_pin, label_pin = run_path(str(HERE.parent / "vt_fill/build.py"))["CONFIG"]["mb110"]
    receipt_path = REFS / "075-npx-vt-c41-joint-2026-11-28.json"
    receipt = json.loads(receipt_path.read_bytes())
    upstream_pin = receipt["prediction_seal_sha256"]
    body_pin = receipt["prediction_seal"]["prediction_sha256"]
    if receipt["predict"] != UPSTREAM or receipt["prediction_seal"]["source_pins"]["mb110"]["query_sha256"] != query_pin:
        raise ValueError("Unexpected build provenance for MB110")
    names = ("UPSTREAM", "UPSTREAM_SEAL", "UPSTREAM_PRED", "SEAL", "PREDICTIONS", "RESULT", "ROWS", "CASES",
             "LIMITS", "OFFSETS", "METHODS", "ARMS", "POLICY")
    declarations = {name: globals()[name] for name in names}
    bindings = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    files = {}
    if args.stage == "predict":
        if args.author_root is None:
            raise ValueError(f"Provide a checkout of MS2Forge {AUTHOR['commit']} with --author-root")
        for original, name in (("rerank/features.py", "author_evidence_rank.py"), ("LICENSE", "MS2Forge-LICENSE.txt")):
            files[name] = (args.author_root / original).read_bytes()
            if sha256(files[name]).hexdigest() != AUTHOR[original]:
                raise ValueError(f"Unexpected MS2Forge source bytes: {original}")
        job, sources = SLUG, [UPSTREAM]
        bond = run_path(str(HERE / "bond_cut_isomer.py"))
        declarations.update({name: bond[name] for name in ("ELEMENT_MASS", "PROTON", "COLUMNS")})
        files["query.parquet"] = (Path(folder) / "blind/test.parquet").read_bytes()
        if sha256(files["query.parquet"]).hexdigest() != query_pin:
            raise ValueError("The exact anonymous query input changed")
        parts = [functions(Path(__file__), ["usable_scans", "graph_scores", "rerank"]),
                 functions(HERE / "candidate_low_support_fragments.py", ["predict"])]
        call = f"predict(tmp,out,{upstream_pin!r},{body_pin!r},{query_pin!r})"
    else:
        if (not re.fullmatch(rf"{OWNER}/{SLUG}/[1-9][0-9]*", args.predict_ref or "")
                or not re.fullmatch(r"[0-9a-f]{64}", args.predict_pin or "")):
            raise ValueError("Provide the exact prediction version and seal SHA-256")
        job, sources = SLUG + "-score", [args.predict_ref]
        control_pin = receipt["result"]["rows_sha256"]
        files["controls.csv"] = receipt_path.with_suffix(".csv").read_bytes()
        files["labels.parquet"] = (Path(folder) / "private/score_labels.parquet").read_bytes()
        if any(sha256(files[file]).hexdigest() != pin
               for file, pin in (("labels.parquet", label_pin), ("controls.csv", control_pin))):
            raise ValueError("Previously frozen independent grading input changed")
        parts = [functions(Path(__file__), ["grade"])]
        call = f"grade(tmp,out,{args.predict_ref!r},{args.predict_pin!r},{label_pin!r},{control_pin!r},{upstream_pin!r})"

    prelude = "import csv, json, math\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n"
    prelude += "from hashlib import sha256\nfrom pathlib import Path\n"
    constants = [f"{name} = {value!r}" for name, value in declarations.items()]
    files["experiment.py"] = "\n\n".join([prelude, *constants, bindings, identity, *parts]).encode()
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    packed = {name: common["pack"](content) for name, content in files.items()}
    runner = f"""import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='evidence-rank-assignment-') as directory:
    tmp=Path(directory)
    for filename,(sealed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(sealed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(filename)
        (tmp/filename).write_bytes(raw)
    sys.path.insert(0,directory)
    from experiment import {args.stage}
    {call}
"""
    compile(runner, job, "exec")
    metadata = dict(id=f"{OWNER}/{job}", title=job, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"] + "/1"],
                    kernel_sources=sources, competition_sources=[], docker_image=common["IMAGE"])
    args.out.mkdir(parents=True, exist_ok=True)
    raw_runner = runner.encode()
    raw_metadata = (json.dumps(metadata, indent=2) + "\n").encode()
    (args.out / "run.py").write_bytes(raw_runner)
    (args.out / "kernel-metadata.json").write_bytes(raw_metadata)
    return dict(ref=metadata["id"] + "/1", runtime_sha256=sha256(raw_runner).hexdigest(),
                metadata_sha256=sha256(raw_metadata).hexdigest(), bytes=len(raw_runner), mounts=sources,
                assets={name: pin for name, (_, pin) in packed.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--author-root", type=Path)
    parser.add_argument("--predict-ref")
    parser.add_argument("--predict-pin")
    print(json.dumps(build(parser.parse_args())))
