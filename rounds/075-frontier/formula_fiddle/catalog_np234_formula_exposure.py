"""Package an offline, exposure-stratified replay of the sealed NP234 ranks."""

import argparse
import ast
import csv
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_glacier_training_exposure import V15_PIN
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-formula-exposure"
STEM = "np234_formula_exposure"
ARMS = ("first_mist", "multi_mist", "multi_mist_forward", "multi_mist_forward_shifted")
COMPARISONS = (
    ("multi_mist_forward", "first_mist"),
    ("multi_mist_forward", "multi_mist"),
    ("multi_mist_forward", "multi_mist_forward_shifted"),
)
CANOPUS_SCOPE = (
    "These are published train/validation exposure proxies, with no claim about the actual checkpoint training roster. "
    "MIST uses the CANOPUS compact public-fold listing. Cohorts and comparisons are fixed, descriptive and based "
    "entirely on the sealed ranks."
)
GLACIER_SCOPE = (
    "GLACIER uses all official MassSpecGym v1.5 train and "
    "validation folds. Spectrum overlap is counted across every frozen acquisition of the query; the selected "
    "single-eV acquisition is also reported separately. The strictest group requires no listed CANOPUS identity, no "
    "GLACIER official-identity or exact/near spectrum match, and a defined generic scaffold with no GLACIER "
    "generic-scaffold match. CANOPUS scaffold exposure is unavailable."
)


def archive_path(spec):
    return mounted(spec["ref"].split("/")[1], spec["file"])


def rows_by_query(spec, panel=None):
    path = archive_path(spec)
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Unexpected archive bytes for {path.name}")
    with path.open(newline="") as stream:
        source = [
            row for row in csv.DictReader(stream)
            if panel is None or row["panel"] == panel
        ]
    rows = {row["molecule_id"]: row for row in source}
    if len(rows) != len(source) or len(rows) != 198:
        raise ValueError(f"Unexpected NP234 roster for {path.name}")
    return rows


def glacier_by_query(spec):
    source = [
        row for row in checked(archive_path(spec), spec["sha256"])
        if row["panel"] == "np234" and row["release"] == "msg_v1_5"
    ]
    by_query = {row["molecule_id"]: row for row in source}
    if len(by_query) != len(source) or len(by_query) != 198:
        raise ValueError("Unexpected NP234 MassSpecGym v1.5 roster")
    return by_query


def fold_hit(folds, level, key):
    return any(folds[fold][level][key] > 0 for fold in ("train", "val"))


def add_glacier_flags(row, exposure):
    published = exposure["overlap"]["all_official"]
    selected = exposure["selected_spectrum_overlap"].get("np234_glacier_measured_ev")
    if row["recorded_single_ev"] != (selected is not None):
        raise ValueError("MassSpecGym selected spectra disagree with the score archive")
    copied = {
        key: fold_hit(published, "spectrum_hits", key)
        for key in ("peaks_exact", "peaks_near_copy")
    }
    row.update(
        glacier_official_identity=fold_hit(published, "structure_hits", "official_identity"),
        glacier_peaks_exact=copied["peaks_exact"],
        glacier_peaks_near_copy=copied["peaks_near_copy"],
        glacier_generic_scaffold=fold_hit(published, "structure_hits", "generic_murcko"),
        glacier_selected_spectrum_copy=(
            any(fold_hit(selected["all_official"], "spectrum_hits", key) for key in copied)
            if selected is not None else None
        ),
    )
    row["any_published_proxy_hit"] = (
        row["mist_canopus_identity"] or row["glacier_official_identity"] or any(copied.values())
    )


def panel_groups(rows, with_glacier):
    groups = {"all": rows}
    flags = ("mist_canopus_identity",)
    if with_glacier:
        flags += (
            "glacier_official_identity", "glacier_peaks_exact", "glacier_peaks_near_copy",
            "glacier_generic_scaffold", "glacier_selected_spectrum_copy", "any_published_proxy_hit",
        )
    for flag in flags:
        eligible = [
            row for row in rows if row[flag] is not None
            and (flag != "glacier_generic_scaffold" or row["generic_scaffold_defined"])
        ]
        for hit in (True, False):
            groups[f"{flag}_{'hit' if hit else 'absent'}"] = [row for row in eligible if row[flag] is hit]
    if with_glacier:
        groups["joint_proxy_absent_with_glacier_scaffold_absent"] = [
            row for row in rows if not row["any_published_proxy_hit"] and row["generic_scaffold_defined"]
            and not row["glacier_generic_scaffold"]
        ]
        groups["generic_scaffold_undefined"] = [row for row in rows if not row["generic_scaffold_defined"]]
    return groups


def score_group(rows):
    if not rows:
        return {"cases": 0, "scaffold_groups": 0, "metrics": {}, "paired": {}}
    return dict(
        cases=len(rows), scaffold_groups=len({row["scaffold"] for row in rows}),
        metrics={arm: summary(rows, arm, arm) for arm in ARMS},
        paired={f"{arm}_vs_{base}": summary(rows, arm, base) for arm, base in COMPARISONS},
    )


def run(out, inputs, expected):
    rank_rows = rows_by_query(inputs["ranks"])
    mist_rows = rows_by_query(inputs["mist"], "np234")
    glacier_rows = glacier_by_query(inputs["glacier"]) if "glacier" in inputs else None
    if rank_rows.keys() != mist_rows.keys() or (glacier_rows is not None and rank_rows.keys() != glacier_rows.keys()):
        raise ValueError("Exposure archives do not share the sealed NP234 query IDs")
    rows = []
    for key, rank in sorted(rank_rows.items()):
        mist = mist_rows[key]
        observed = bool(rank["recorded_single_ev"])
        if mist["measured_ev"] != str(observed) or mist["listed_canopus"] not in {"True", "False"}:
            raise ValueError("Unexpected CANOPUS or observed-energy metadata")
        if int(mist["mist"]) != int(rank["first_mist"]):
            raise ValueError("MIST exposure and combination files disagree on the frozen baseline rank")
        arm_ranks = {arm: int(rank[arm]) for arm in ARMS}
        if any(value < 0 for value in arm_ranks.values()):
            raise ValueError("Negative rank in the score archive")
        row = dict(
            molecule_id=key, scaffold=rank["scaffold"], recorded_single_ev=observed,
            generic_scaffold_defined=rank["scaffold"] != key, mist_canopus_identity=mist["listed_canopus"] == "True",
            **{arm: value if value <= 25 else 0 for arm, value in arm_ranks.items()},
        )
        if glacier_rows is not None:
            add_glacier_flags(row, glacier_rows[key])
        rows.append(row)
    measured = [row for row in rows if row["recorded_single_ev"]]
    if len(measured) != 132 or sum(row["mist_canopus_identity"] for row in rows) != 111:
        raise ValueError("Frozen NP234 energy or CANOPUS inventory changed")
    results = {}
    for panel_name, panel_rows in (("all", rows), ("recorded_single_ev", measured)):
        groups = panel_groups(panel_rows, glacier_rows is not None)
        scores = {name: score_group(group) for name, group in groups.items()}
        for arm, old in expected[panel_name].items():
            current = scores["all"]["metrics"][arm]
            if abs(current["mrr25"] - old["mrr25"]) > 1e-12 or any(
                current["cutoffs"][k]["count"] != old["top"][k] for k in (1, 5, 25)
            ):
                raise ValueError(f"Sealed {panel_name} score does not reproduce for {arm}")
        results[panel_name] = scores
    path = out / f"{STEM}_rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / f"{STEM}_result.json", dict(
        status="scored", device="cpu", cases=len(rows), recorded_single_ev_cases=len(measured),
        glacier_proxy_available=glacier_rows is not None, inputs=inputs, per_query_sha256=digest(path),
        panels=results, scope=f"{CANOPUS_SCOPE} {GLACIER_SCOPE}" if glacier_rows is not None else CANOPUS_SCOPE,
    ))


def build(out, with_glacier):
    refs = ROOT / "data/references"

    def receipt(name):
        return json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())

    def archive(name, file):
        d = receipt(name)
        pin = d["result"]["per_query_sha256"]
        if (d["status"] != "SCORED" or d["scorer_status"] != "COMPLETE"
                or digest(refs / f"075-{name}-2026-11-28.csv") != pin):
            raise ValueError(f"Need the locally verified, sealed {name} score")
        return d, dict(ref=d["scorer"], file=file, sha256=pin)

    ranks, rank_input = archive("np234-formula-forward", "np234_formula_forward_rows.csv")
    mist, mist_input = archive("catalog-mist-domain-audit", "catalog_mist_domain_audit_rows.csv")
    freeze, canopus = map(receipt, ("np234-transfer-freeze", "np234-transfer-canopus-exposure"))
    result = ranks["result"]
    if (ranks["seal_sha256"] != result["seal_sha256"]
            or result["input_sha256"]["first"] != mist["result"]["input_seals"]["np234"]
            or mist["result"]["exposure_sha256"] != canopus["result"]["exposure_sha256"]
            or result["label_seal_sha256"] != freeze["labels_seal_sha256"]
            or canopus["labels_seal_sha256"] != freeze["labels_seal_sha256"]):
        raise ValueError("Score and exposure receipts refer to different frozen inputs")
    inputs = dict(ranks=rank_input, mist=mist_input)
    if with_glacier:
        glacier = receipt("catalog-glacier-training-exposure")
        if glacier["status"] != "AUDITED" or glacier["audit_status"] != "COMPLETE":
            raise ValueError("Wait for the complete, verified MassSpecGym v1.5 audit")
        g = glacier["result"]
        p = g["panel_pins"]
        if (digest(refs / glacier["per_query"]) != g["rows_sha256"]
                or g["source_folds"]["msg_v1_5"]["sha256"] != V15_PIN
                or p["np234_blind"] != freeze["blind_seal_sha256"] or p["np234_labels"] != freeze["labels_seal_sha256"]):
            raise ValueError("MassSpecGym audit does not match the sealed NP234 roster and published source")
        inputs["glacier"] = dict(
            ref=glacier["audit"], file="glacier_training_exposure_rows.json", sha256=g["rows_sha256"],
        )
    expected = {}
    for panel, archive_panel in result["panels"].items():
        expected[panel] = {}
        for arm in ARMS:
            metric = archive_panel["metrics"][arm]
            expected[panel][arm] = dict(
                mrr25=metric["mrr25"], top={k: metric["cutoffs"][str(k)]["count"] for k in (1, 5, 25)},
            )
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    summary_source = (HERE.parent / "source_rank_fusion/npx_head_protection.py").read_text()
    node = next(node for node in ast.parse(summary_source).body if isinstance(node, ast.FunctionDef) and node.name == "summary")
    summary_function = ast.get_source_segment(summary_source, node)
    helpers = (checked, digest, emit, mounted, archive_path, rows_by_query, glacier_by_query, fold_hit, add_glacier_flags,
               panel_groups, score_group, run)
    script = "\n\n".join((
        "import csv,json\nfrom collections import defaultdict\nfrom hashlib import sha256\nfrom pathlib import Path",
        "\n".join(f"{k}={globals()[k]!r}" for k in ("STEM", "ARMS", "COMPARISONS", "CANOPUS_SCOPE", "GLACIER_SCOPE")),
        *(getsource(function) for function in helpers),
        summary_function,
        f"run(Path('/kaggle/working'), {inputs!r}, {expected!r})\n",
    ))
    slug = SLUG + ("-joint" if with_glacier else "-canopus")
    compile(script, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(script)
    metadata = dict(
        id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
        dataset_sources=[], kernel_sources=[spec["ref"] for spec in inputs.values()], competition_sources=[],
    )
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-glacier", action="store_true")
    args = parser.parse_args()
    build(args.out, args.with_glacier)
