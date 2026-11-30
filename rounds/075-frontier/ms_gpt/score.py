"""Score the four WHUF identities only after checking the anonymous prediction seal."""

from hashlib import sha256
import json
from pathlib import Path

ARMS = ("band", "point")
OUT = Path("/kaggle/working")


def score(label_bytes, expected_seal_sha, expected_driver_sha):
    seal_path, = (p for p in Path("/kaggle/input").rglob("msgpt_whuf_seal.json")
                  if "enveda-whuf-four-msgpt-v2" in p.parts)
    seal_bytes = seal_path.read_bytes()
    if sha256(seal_bytes).hexdigest() != expected_seal_sha:
        raise ValueError("Unexpected anonymous seal")
    seal = json.loads(seal_bytes)
    prediction_bytes = (seal_path.parent / "msgpt_whuf_predictions.json").read_bytes()
    if (seal["status"] != "sealed" or seal["driver_sha256"] != expected_driver_sha or
            sha256(prediction_bytes).hexdigest() != seal["predictions_sha256"]):
        raise ValueError("Expected bound and complete anonymous predictions")
    predictions = json.loads(prediction_bytes)
    if len(predictions) != 4 or any(set(row["arms"]) not in (set(ARMS), set()) for row in predictions.values()):
        raise ValueError("Unexpected prediction groups")
    for row in predictions.values():
        for arm in row["arms"].values():
            candidates = arm["ranked"]
            if arm["draws"] != 64 or [r["rank"] for r in candidates] != list(range(1, len(candidates) + 1)):
                raise ValueError("Invalid draw count or rank sequence")
            if any(abs(r["mass_error_ppm"]) > 10 for r in candidates) or len(candidates) > 25:
                raise ValueError("Invalid mass error or candidate count")
    labels = json.loads(label_bytes)
    if labels.keys() != predictions.keys():
        raise ValueError("Unexpected author label IDs")
    rows = {}
    for query, truth in labels.items():
        pred = predictions[query]
        row = rows[query] = dict(blind_formula=pred.get("formula"), label_formula=truth["normalized_formula"],
                                 blind_formula_correct=pred.get("formula") == truth["normalized_formula"],
                                 status=pred["status"], arms={})
        for arm in ARMS:
            result = pred["arms"].get(arm, {})
            candidates = result.get("ranked", [])
            hit = next((r for r in candidates if r["key"] == truth["key"] and r["heavy"] == truth["heavy"]), None)
            row["arms"][arm] = dict(
                rank=hit["rank"] if hit else None, hit_from_repair=bool(hit and "parent_key" in hit),
                candidates=len(candidates), draws=result.get("draws", 0), decoded=result.get("decoded", 0),
                exact_mass_formula_draws=result.get("exact_mass_formula_draws", 0),
                seconds=result.get("seconds", 0),
            )
    metrics = {}
    for arm in ARMS:
        ranks = [row["arms"][arm]["rank"] for row in rows.values()]
        metrics[arm] = {f"top{k}": sum(rank is not None and rank <= k for rank in ranks) for k in (1, 5, 25)}
        metrics[arm]["mrr25"] = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
    report = dict(status="scored", seal=seal, seal_sha256=expected_seal_sha,
                  labels_sha256=sha256(label_bytes).hexdigest(), metrics=metrics, rows=rows)
    (OUT / "msgpt_whuf_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
