"""Build detached MB110 replay and score jobs for the MS-GPT likelihood arm."""

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path


HOME = Path(__file__).resolve().parent
POSTERIOR = "jiyujia/enveda-075-diffms-mb110-mist-posteriors/1"
ELIGIBLE = "jiyujia/enveda-075-diffms-mb110-mist-overlap/1"
POSTERIOR_SEAL = "diffms_mb110_mist_posteriors.json"
POSTERIOR_FILE = "diffms_mb110_mist_posteriors.npz"
OVERLAP_SEAL = "diffms_mb110_mist_provenance.json"
ELIGIBLE_FILE = "diffms_mb110_mist_eligible.json"
STOCK = "ccjjllt/enveda-075-0511-mb110-native-top5/1"
STOCK_PIN = "e0734145d51ec69e012218bc4f10fa74e86c628aab8e01466b9d49925292a4c3"
LABELS = "jiyujia/enveda-075b-external-massbank-202611/1"
LABEL_PIN = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
MIST_PIN = "6f8df582df36aa4a984f120efee14ee0a62f3a7723caa770b856a6e704236727"
ROSTER_PIN = "815cdd07e8f7ed7a2a99c53c38b78e5b9ea7f1cc03149dbcea82598fe057d11b"
BLIND = "jiyujia/enveda-075-mb110-msgpt-likelihood/1"
GRADE = "jiyujia/enveda-075-mb110-msgpt-likelihood-grade/1"
METRIC = "metric/rdkit-2026-3-3-wheel/1"
ASSET = "flyfish666/casmi26-ms-gpt-20261031-public-assets/1"
VIEWS = ("measured", "shifted", "matched_wrong")
SCORERS = ("likelihood_ratio", "raw_token", "morgan_logodds", "morgan_tanimoto")
ARMS = ("stock", "formula_only", *(f"{view}_{scorer}" for view in VIEWS for scorer in SCORERS))
ACTIVE_BITS = 32
PREDICTIONS = "mb110_msgpt_likelihood_orders.json"
BLIND_SEAL = "mb110_msgpt_likelihood_seal.json"
RESULT_JSON = "mb110_msgpt_likelihood_grade.json"


def mounted(ref, name, expected=None):
    slug = ref.split("/")[1]
    path, = {p.resolve() for p in INPUT.rglob(name) if slug in p.parts}
    if expected and digest(path) != expected:
        raise ValueError(f"Pinned input differs: {ref}/{name}")
    return path


def emit(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return digest(path)


def read_stock():
    rows = list(csv.DictReader(io.StringIO(mounted(STOCK, "koushik_stock.csv", STOCK_PIN).read_text())))
    stock = {row["molecule_id"]: row["smiles"].split(";") for row in rows}
    if len(stock) != len(rows) or len(stock) != 110 or any(len(slate) != 25 for slate in stock.values()):
        raise ValueError("Exact v80 stock slate shape changed")
    return stock


def sorted_positions(positions, scores):
    order = list(range(25))
    candidate_order = sorted(zip(positions, scores, strict=True), key=lambda x: (-float(x[1]), x[0]))
    for destination, (old, _) in zip(positions, candidate_order, strict=True):
        order[destination] = old
    return order


def run_blind():
    import numpy as np
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from safe import SAFEEncodeError, SAFEFragmentationError
    from safe.converter import SAFEConverter
    import torch

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected exact scoring chemistry")
    if any(INPUT.rglob("labels.parquet")):
        raise ValueError("Prediction process must only mount label-free files")
    pre = json.loads(mounted(POSTERIOR, POSTERIOR_SEAL, UPSTREAM_SHA).read_bytes())
    qualification = json.loads(mounted(ELIGIBLE, OVERLAP_SEAL, pre.get("overlap_sha256")).read_bytes())
    if (pre["labels_mounted"] or pre["mist_sha256"] != MIST_PIN or qualification["labels_exported"]
            or qualification["roster_sha256"] != ROSTER_PIN
            or qualification["eligible_sha256"] != pre["eligible_sha256"]):
        raise ValueError("Unverified MIST checkpoint or independent training-isolation provenance")
    eligible = json.loads(mounted(ELIGIBLE, ELIGIBLE_FILE, pre["eligible_sha256"]).read_bytes())
    archive = mounted(POSTERIOR, POSTERIOR_FILE, pre["posteriors_sha256"])
    with np.load(archive, allow_pickle=False) as data:
        mids, formulas = data["mids"].tolist(), data["formulas"].tolist()
        posterior = {view: data[view].copy() for view in VIEWS}
        fragments = {view: data[f"{view}_fragments"].tolist() for view in VIEWS}
    if (mids != sorted(eligible) or len(mids) != len(set(mids)) or not mids or len(mids) != pre["cases"]
            or len(mids) != qualification["eligible"] or len(formulas) != len(mids)):
        raise ValueError("Posterior roster must exactly equal independently isolated blind queries")
    for view in VIEWS:
        if posterior[view].shape != (len(mids), 4096) or posterior[view].dtype != np.float32:
            raise ValueError("Malformed MIST posterior matrix")
        seen = 0
        for array, count in zip(posterior[view], fragments[view], strict=True):
            if count == -1 and view == "matched_wrong" and np.isnan(array).all():
                continue
            if count < 0 or not (np.isfinite(array).all() and (array >= 0).all() and (array <= 1).all()):
                raise ValueError("Unexpected missing or non-probabilistic MIST fingerprint")
            seen += 1
        if seen != pre["available_cases"][view]:
            raise ValueError("Posterior coverage differs from upstream seal")
    stock = read_stock()
    if not set(mids) <= stock.keys():
        raise ValueError("MIST roster not in exact v80 slate")

    assets, entries = asset_root()
    decoder, tokenizer, max_tokens = load_decoder(assets)
    encoder = SAFEConverter(slicer="brics")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    orders, counts = {}, Counter()
    zero = np.zeros(4096, dtype=np.float32)
    with torch.inference_mode():
        for n, (mid, formula) in enumerate(zip(mids, formulas, strict=True)):
            positions, states, fps = [], [], []
            for i, literal in enumerate(stock[mid]):
                mol = Chem.MolFromSmiles(literal)
                if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
                    continue
                Chem.RemoveStereochemistry(mol)
                if rdMolDescriptors.CalcMolFormula(mol) != formula:
                    continue
                counts["formula_positions"] += 1
                try:
                    seq = tokenize_candidate(mol, tokenizer, encoder, max_tokens)
                except (SAFEEncodeError, SAFEFragmentationError, ValueError, RuntimeError):
                    counts["unsupported_safe_positions"] += 1
                    continue
                positions.append(i)
                states.append(seq)
                fps.append(morgan.GetFingerprintAsNumPy(mol))
            arm_orders = {arm: list(range(25)) for arm in ARMS}
            arms_available = {view: fragments[view][n] > 0 or view == "cls_only" for view in VIEWS}
            orders[mid] = {"mutable": positions, "available": arms_available, "orders": arm_orders}
            if len(positions) < 2:
                counts["fewer_than_two_same_formula_SAFE"] += 1
                continue
            counts["same_formula_supported_cases"] += 1
            for v, ok in arms_available.items():
                counts[f"{v}_actionable_cases"] += int(ok)
            fp_mat = np.stack(fps)
            batch = prepare_token_batch(states, formula, tokenizer.eos_token_id)
            lengths = batch[1][:, 1:].sum(1)
            zero_scores, _ = teacher_scores(decoder, batch, zero)
            arm_orders["formula_only"] = sorted_positions(positions, zero_scores / lengths)
            for view in VIEWS:
                if not arms_available[view]:
                    continue
                probabilities = posterior[view][n]
                ranking = np.argsort(-probabilities, kind="stable")
                bits = np.zeros(4096, dtype=np.float32)
                bits[ranking[:ACTIVE_BITS]] = 1
                logp, _ = teacher_scores(decoder, batch, bits)
                calibrated = np.clip(probabilities.astype(np.float64), 1e-7, 1.0 - 1e-7)
                log_odds = np.log(calibrated / (1.0 - calibrated))
                intersection = fp_mat @ bits
                scores = {"likelihood_ratio": (logp - zero_scores) / lengths,
                          "raw_token": logp / lengths, "morgan_logodds": fp_mat @ log_odds,
                          "morgan_tanimoto": intersection / (fp_mat.sum(1) + ACTIVE_BITS - intersection)}
                for method, values in scores.items():
                    arm_orders[f"{view}_{method}"] = sorted_positions(positions, values)
    seal = {"status": "sealed", "no_labels": True, "competition_submission": False, "cases": len(orders),
            "counts": counts, "active_bits": ACTIVE_BITS, "upstream_sha256": UPSTREAM_SHA,
            "posterior_sha256": pre["posteriors_sha256"], "eligibility_sha256": pre["eligible_sha256"],
            "stock_sha256": STOCK_PIN, "decoder_sha256": entries[MODEL_PATH]["sha256"],
            "source_sha256": digest(Path(__file__)), "seconds": monotonic() - started,
            "predictions_sha256": emit(OUTPUT / PREDICTIONS, orders)}
    emit(OUTPUT / BLIND_SEAL, seal)
    print(json.dumps(seal), flush=True)


def paired_summary(rows):
    from collections import defaultdict
    import numpy as np

    if not rows:
        return {"cases": 0}
    stats, comparisons = {}, {}
    for arm in ARMS:
        ranks = [row[arm] for _, row in rows]
        stats[arm] = {"mrr25": sum(1 / rank for rank in ranks if rank) / len(rows),
                      "top1": ranks.count(1), "top5": sum(0 < rank <= 5 for rank in ranks),
                      "top25": sum(rank > 0 for rank in ranks)}
    controls = ["stock", "measured_morgan_logodds", "measured_morgan_tanimoto", "formula_only",
                "shifted_likelihood_ratio", "matched_wrong_likelihood_ratio"]
    if "cls_only" in VIEWS:
        controls.append("cls_only_likelihood_ratio")
    for baseline in controls:
        arm = "measured_likelihood_ratio"
        differences = defaultdict(list)
        for scaffold, ranks in rows:
            a, b = ranks[arm], ranks[baseline]
            differences[scaffold].append((1 / a if a else 0) - (1 / b if b else 0))
        sums = np.array([sum(x) for x in differences.values()])
        sizes = np.array([len(x) for x in differences.values()])
        count = len(sizes)
        draw = np.random.default_rng(20261201).integers(0, count, (4000, count))
        intervals = np.quantile(sums[draw].sum(1) / sizes[draw].sum(1), [0.025, 0.975]).tolist()
        comparisons[f"{arm}_vs_{baseline}"] = dict(
            delta=float(sums.sum()) / len(rows), paired_ci95=intervals,
            truth_rank_changed=sum(row[arm] != row[baseline] for _, row in rows),
        )
    return dict(cases=len(rows), scaffold_clusters=len(differences), by_arm=stats, comparisons=comparisons)


def posterior_diagnostic(seal, orders):
    import numpy as np

    upstream = json.loads(mounted(POSTERIOR, POSTERIOR_SEAL,
                                  seal["upstream_sha256"]).read_bytes())
    if upstream["posteriors_sha256"] != seal["posterior_sha256"] or upstream["labels_mounted"]:
        raise ValueError("Unexpected original posterior used for blinded orders")
    file = mounted(POSTERIOR, POSTERIOR_FILE, seal["posterior_sha256"])
    def distances(real, other):
        if not len(real):
            return {"posterior_pairs": 0}
        absolute = np.abs(other - real)
        left = np.argsort(-real, axis=1, kind="stable")[:, :ACTIVE_BITS]
        right = np.argsort(-other, axis=1, kind="stable")[:, :ACTIVE_BITS]
        shared = [len(set(a) & set(b)) for a, b in zip(left, right, strict=True)]
        return dict(posterior_pairs=len(real), bitwise_identical_pairs=int((absolute.max(axis=1) == 0).sum()),
                    max_absolute_difference=float(absolute.max()), mean_absolute_difference=float(absolute.mean()),
                    min_common_top32=min(shared), mean_common_top32=float(np.mean(shared)),
                    all_top32_same=int(sum(x == ACTIVE_BITS for x in shared)))

    answer = {}
    with np.load(file, allow_pickle=False) as data:
        mids = data["mids"].tolist()
        if set(mids) != orders.keys() or len(mids) != len(orders):
            raise ValueError("Posterior IDs differ from independent predictions")
        measured = data["measured"]
        answer["distinct_measured_posteriors"] = len(np.unique(measured, axis=0))
        for control in VIEWS[1:]:
            available = data[f"{control}_fragments"] >= 0
            control_posterior = data[control]
            indexes = [i for i, mid in enumerate(mids)
                       if len(orders[mid]["mutable"]) >= 2 and orders[mid]["available"]["measured"]
                       and orders[mid]["available"][control]]
            common_orders = Counter()
            for i in indexes:
                row = orders[mids[i]]["orders"]
                common_orders.update(method for method in SCORERS
                                     if row[f"measured_{method}"] == row[f"{control}_{method}"])
            answer[control] = dict(all_posterior_pairs=distances(measured[available], control_posterior[available]),
                                   actionable_pairs=distances(measured[indexes], control_posterior[indexes]),
                                   identical_order_counts={m: common_orders[m] for m in SCORERS})
    return answer


def run_grade():
    import pyarrow.parquet as pq

    identify = metric_identity()
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    summary = json.loads(mounted(BLIND, BLIND_SEAL, UPSTREAM_SHA).read_bytes())
    orders = json.loads(mounted(BLIND, PREDICTIONS, summary["predictions_sha256"]).read_bytes())
    if (summary["status"] != "sealed" or not summary["no_labels"] or summary["competition_submission"]
            or summary["stock_sha256"] != STOCK_PIN or summary["active_bits"] != ACTIVE_BITS
            or len(orders) != summary["cases"]):
        raise ValueError("Expected the original label-free replay seal")
    stocks = read_stock()
    labels = pq.read_table(mounted(LABELS, "labels.parquet", LABEL_PIN),
                           columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    truth = {row["molecule_id"]: row for row in labels}
    if len(truth) != len(labels) or not orders.keys() <= truth.keys() == stocks.keys():
        raise ValueError("Exact held source and candidate IDs changed")
    all_rows, real, shifted, wrong = [], [], [], []
    tautomer = rdMolStandardize.TautomerEnumerator()
    for mid, row in orders.items():
        label = truth[mid]
        target = identify(label["truth_smiles"])
        keys = [identify(s) for s in stocks[mid]]
        if target != label["candidate_id"] or len(set(keys)) != 25:
            raise ValueError("Metric identity does not match frozen panels")
        ranks = {}
        if set(row["orders"]) != set(ARMS):
            raise ValueError("Missing prespecified controls")
        mutable = set(row["mutable"])
        for arm, perm in row["orders"].items():
            if (sorted(perm) != list(range(25)) or any(a != b and (arm == "stock" or a not in mutable)
                                                        for a, b in enumerate(perm))):
                raise ValueError("An arm changed out-of-formula candidates or the slate budget")
            ranks[arm] = next((i for i, v in enumerate(perm, 1) if keys[v] == target), 0)
        mol = Chem.MolFromSmiles(label["truth_smiles"])
        Chem.RemoveStereochemistry(mol)
        scaffold = MurckoScaffold.GetScaffoldForMol(tautomer.Canonicalize(mol))
        key = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else mid
        scoped = (key, ranks)
        all_rows.append(scoped)
        if len(mutable) >= 2 and row["available"]["measured"]:
            real.append(scoped)
            if row["available"]["shifted"]:
                shifted.append(scoped)
            if row["available"]["matched_wrong"]:
                wrong.append(scoped)
    result = dict(status="scored", competition_submission=False, labels_exported=False,
                  decoder_structure_pretraining_membership="unaudited",
                  source_sha256=digest(Path(__file__)),
                  prediction_seal_sha256=UPSTREAM_SHA, counts=summary["counts"],
                  posterior_diagnostic=posterior_diagnostic(summary, orders),
                  all_eligible=paired_summary(all_rows), measured_actionable=paired_summary(real),
                  measured_and_shifted=paired_summary(shifted), strict_wrong_spectrum=paired_summary(wrong))
    emit(OUTPUT / RESULT_JSON, result)
    print(json.dumps(result), flush=True)


def build(stage, upstream, out, upstream_ref=None, encoder="msg"):
    import ast
    from inspect import getsource
    import re

    names = ("POSTERIOR", "ELIGIBLE", "STOCK", "STOCK_PIN", "LABELS", "LABEL_PIN", "MIST_PIN", "ROSTER_PIN",
             "BLIND", "VIEWS", "SCORERS", "ARMS", "ACTIVE_BITS", "PREDICTIONS", "BLIND_SEAL", "RESULT_JSON",
             "POSTERIOR_SEAL", "POSTERIOR_FILE", "OVERLAP_SEAL", "ELIGIBLE_FILE")
    constants = {name: globals()[name] for name in names}
    grade_ref = GRADE
    if encoder == "canopus":
        source = (HOME / "msgpt_canopus_mb110_posteriors.py").read_text()
        permitted = {"POSTERIOR", "OVERLAP", "CANOPUS_MODEL_SHA", "POSTERIOR_SEAL", "POSTERIOR_FILE",
                     "OVERLAP_SEAL", "ELIGIBLE", "VIEWS"}
        module = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(source).body
                  if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in permitted}
        constants.update({name: module[name] for name in ("POSTERIOR", "POSTERIOR_SEAL", "POSTERIOR_FILE",
                                                         "OVERLAP_SEAL", "VIEWS")})
        constants.update(ELIGIBLE=module["OVERLAP"], ELIGIBLE_FILE=module["ELIGIBLE"],
                         MIST_PIN=module["CANOPUS_MODEL_SHA"],
                         BLIND="jiyujia/enveda-075-mb110-canopus-msgpt-likelihood/1")
        constants["ARMS"] = ("stock", "formula_only",
                             *(f"{view}_{method}" for view in constants["VIEWS"] for method in SCORERS))
        grade_ref = "jiyujia/enveda-075-mb110-canopus-msgpt-likelihood-grade/1"
    expected_ref = constants["POSTERIOR" if stage == "blind" else "BLIND"]
    upstream_ref = upstream_ref or expected_ref
    if (not re.fullmatch(r"[0-9a-f]{64}", upstream)
            or not re.fullmatch(re.escape(expected_ref.rsplit("/", 1)[0]) + r"/[1-9][0-9]*", upstream_ref)):
        raise ValueError("Specify the exact approved upstream version and its SHA-256")
    shared = (HOME / "msgpt_conditional_likelihood.py").read_text()
    constants["POSTERIOR" if stage == "blind" else "BLIND"] = upstream_ref
    constants["UPSTREAM_SHA"] = upstream
    boilerplate = "import csv, io\nfrom collections import Counter\n" + "\n".join(
        f"{name} = {value!r}" for name, value in constants.items())
    tools = [mounted, emit, read_stock]
    extra_source = ""
    imports = ""
    if stage == "blind":
        tools += [sorted_positions, run_blind]
        call = "run_blind() if '--msgpt-blind' in sys.argv else install_and_run('--msgpt-blind')"
        ref, datasets, kernels = constants["BLIND"], [ASSET, METRIC], [upstream_ref, constants["ELIGIBLE"], STOCK]
    else:
        tools += [paired_summary, posterior_diagnostic, run_grade]
        score_source = (HOME / "diffms_fp2mol_grade.py").read_text()
        helper, = [n for n in ast.parse(score_source).body
                   if isinstance(n, ast.FunctionDef) and n.name == "metric_identity"]
        extra_source = ast.get_source_segment(score_source, helper)
        imports = "from packaging.tags import sys_tags\nfrom packaging.utils import parse_wheel_filename"
        call = "run_grade()"
        ref, datasets, kernels = grade_ref, [METRIC], [upstream_ref, constants["POSTERIOR"], STOCK, LABELS]
    chunks = [shared.partition('\nif __name__ == "__main__":')[0], imports, boilerplate, extra_source,
              *map(getsource, tools), call]
    program = "\n\n".join(chunks) + "\n"
    compile(program, ref, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(program)
    metadata = dict(id=ref.rsplit("/", 1)[0], title=ref.split("/")[1], code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=datasets, kernel_sources=kernels, competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "grade"))
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--upstream-ref")
    parser.add_argument("--encoder", choices=("msg", "canopus"), default="msg")
    parser.add_argument("--out", required=True, type=Path)
    build(**vars(parser.parse_args()))
