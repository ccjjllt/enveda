"""在隔离作业中按相同的第 25 槽预算比较结构生成候选。"""

import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
PRED_SLUG = "enveda-075-diffms-fp2mol-pilot"
REPORT_STEM = "diffms_fp2mol_pilot"
ARMS = ("formula_only", "random_32_bits")
EXPECTED_DRAWS = 8
STOCK_SLUG = "enveda-075-0511-mb110-native-top5"
STOCK_PIN = "e0734145d51ec69e012218bc4f10fa74e86c628aab8e01466b9d49925292a4c3"
LABEL_SLUG = "enveda-075b-external-massbank-202611"
LABEL_PIN = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
POSTERIOR_SLUG = "enveda-075-diffms-mb110-mist-posteriors"


def file_for(slug, name):
    files = {file.resolve() for file in INPUT.rglob(name) if slug in file.parts}
    file, = files
    return file


def fetch(slug, name, sha256):
    raw = file_for(slug, name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Frozen artifact digest differs: {slug}/{name}")
    return raw


def metric_identity():
    tags = set(sys_tags())
    wheels = {path.resolve() for path in INPUT.rglob("rdkit-2026.3.3-*.whl")
              if tags & parse_wheel_filename(path.name)[3]}
    wheel, = wheels
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)

    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected original competition metric RDKit")
    RDLogger.DisableLog("rdApp.*")
    tautomer = rdMolStandardize.TautomerEnumerator()

    def identify(literal):
        mol = Chem.MolFromSmiles(literal)
        if mol is None:
            raise ValueError("Invalid structure in frozen candidate list")
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(tautomer.Canonicalize(mol))[:14]
        if len(key) != 14:
            raise ValueError("Candidate could not be mapped to a scoring identity")
        return key

    return identify


def posterior_diagnostics(summary, selected):
    import numpy as np

    source = fetch(POSTERIOR_SLUG, "diffms_mb110_mist_posteriors.npz", summary["posteriors_sha256"])
    with np.load(io.BytesIO(source), allow_pickle=False) as posteriors:
        indices = {mid: idx for idx, mid in enumerate(posteriors["mids"].tolist())}
        measured, shifted = posteriors["measured"], posteriors["shifted"]

    def top32(vector):
        return set(np.argsort(-vector, kind="stable")[:32].tolist())

    def fold(vector):
        return 1 - (1 - vector[:2048]) * (1 - vector[2048:])

    rows = {}
    for mid in selected:
        left, right = measured[indices[mid]], shifted[indices[mid]]
        rows[mid] = {"max_abs_raw_4096": float(np.max(np.abs(left - right))),
                     "raw_4096_top32_intersection": len(top32(left) & top32(right)),
                     "folded_2048_top32_intersection": len(top32(fold(left)) & top32(fold(right)))}
    distinct = sum(row["folded_2048_top32_intersection"] < 32 for row in rows.values())
    if distinct != summary.get("distinct_measured_shifted_fingerprints", distinct):
        raise ValueError("Independently reconstructed top-32 conditioning bits differ from generation")
    return {"cases": rows, "folded_top32_distinct_cases": distinct,
            "posteriors_sha256": summary["posteriors_sha256"]}


def main():
    identify = metric_identity()
    summary = json.loads(file_for(PRED_SLUG, f"{REPORT_STEM}.json").read_bytes())
    if summary["labels_mounted"] or not summary["cases"] or summary["draws_per_case_per_arm"] != EXPECTED_DRAWS:
        raise ValueError("Unexpected frozen pilot protocol")
    result = json.loads(fetch(PRED_SLUG, f"{REPORT_STEM}_predictions.json", summary["predictions_sha256"]))
    stock = list(csv.DictReader(io.StringIO(fetch(STOCK_SLUG, "koushik_stock.csv", STOCK_PIN).decode())))
    original = {row["molecule_id"]: row["smiles"].split(";") for row in stock}
    labels = pq.read_table(io.BytesIO(fetch(LABEL_SLUG, "labels.parquet", LABEL_PIN)),
                           columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    truth = {row["molecule_id"]: row for row in labels}
    if len(original) != 110 or len(truth) != 110 or len(result) != summary["cases"] or not result.keys() <= truth.keys() == original.keys():
        raise ValueError("Candidate and external label rosters are not aligned")
    arms = ARMS
    cases = []
    for mid, record in result.items():
        target = identify(truth[mid]["truth_smiles"])
        if target != truth[mid]["candidate_id"]:
            raise ValueError("Identity mismatch in original external test labels")
        existing = [identify(literal) for literal in original[mid]]
        if len(existing) != 25 or len(set(existing)) != 25:
            raise ValueError("Expected 25 non-duplicate v80 slots")
        offered = {}
        all_keys = {}
        for arm in arms:
            keys = [identify(literal) for literal in record[arm]["candidates"]]
            if len(set(keys)) != len(keys):
                raise ValueError("Generated candidates not normalized and de-duplicated")
            all_keys[arm] = keys
            offered[arm] = next((key for key in keys if key not in existing), None)
        matched = all(offered.values())
        rank = existing.index(target) + 1 if target in existing else 0
        row = {"baseline": rank, "matched": matched}
        for arm in arms:
            overlay = existing[:24] + [offered[arm]] if matched else existing
            row[arm] = overlay.index(target) + 1 if target in overlay else 0
            row[f"{arm}_reached"] = target in all_keys[arm]
        cases.append(row)
    result_summary = {"cases": len(cases), "generative_comparison": "slot 25, both arms must offer one novel identity",
                      "matched_actions": sum(row["matched"] for row in cases), "labels_exported": False,
                      "prediction_sha256": summary["predictions_sha256"], "by_arm": {}}
    for arm in ("baseline", *arms):
        ranks = [row[arm] for row in cases]
        result_summary["by_arm"][arm] = {
            "top25": sum(rank > 0 for rank in ranks), "mrr25": sum(1 / rank for rank in ranks if rank) / len(ranks),
            "gains": sum(row[arm] > 0 and row["baseline"] == 0 for row in cases),
            "losses": sum(row[arm] == 0 and row["baseline"] > 0 for row in cases),
        }
        if arm != "baseline":
            result_summary["by_arm"][arm]["draw_set_hits"] = sum(row[f"{arm}_reached"] for row in cases)
    if ARMS == ("measured", "shifted"):
        result_summary["posterior_diagnostics"] = posterior_diagnostics(summary, sorted(result))
    (OUTPUT / f"{REPORT_STEM}_grade.json").write_text(json.dumps(result_summary, indent=2) + "\n")
    print(json.dumps(result_summary), flush=True)


if __name__ == "__main__":
    main()
