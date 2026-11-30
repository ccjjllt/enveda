"""Package a label-side Split A composition audit of the scored UltraMS replay."""

import argparse
from base64 import b64decode, b64encode
from collections import Counter
import csv
import gzip
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_score as score


HERE = Path(__file__).resolve().parent
baseline = score.baseline
SLUG = "enveda-075-ultrams-mb110-head-exposure"
RESULT = "ultrams_mb110_split_a_exposure.json"
ROWS = "ultrams_mb110_split_a_exposure_rows.csv"
SCORE_RESULT = score.RESULT
SCORE_ROWS = score.ROWS
FORMULA_TABLE = Path("/private/tmp/enveda-ultrams-msnlib-formula-split-1129aa.csv.gz")
FORMULA_REVISION = "57ea342e927d4f4a76665c25484cefe9d16cda8b"
FORMULA_URL = ("https://huggingface.co/datasets/dsadd4/UltraMS-MSnLib-Benchmark/resolve/"
               f"{FORMULA_REVISION}/split_A_full_msnlib/formula_split.csv.gz")
FORMULA_PIN = "d52d77139c06d8662972fa638981894cf9f88fb3a5da1e1b73017b939d19fd4a"
FORMULA_BYTES = 86_748
FOLDS = {"train": (16_885, 446_667), "val": (2_110, 55_980), "test": (2_112, 57_437)}


def heavy_composition(formula):
    neutral = re.sub(r"[+-][0-9]*$", "", formula)
    elements = Counter()
    for component in re.split(r"[.·]", neutral):
        tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", component)
        if not tokens or "".join(element + n for element, n in tokens) != component:
            raise ValueError(f"Unsupported Split A elemental formula: {formula!r}")
        for element, multiplicity in tokens:
            n = int(multiplicity or "1")
            if n <= 0:
                raise ValueError(f"Invalid Split A element count: {formula!r}")
            if element != "H":
                elements[element] += n
    return tuple(sorted(elements.items()))


def split_compositions(raw):
    if len(raw) != FORMULA_BYTES or sha256(raw).hexdigest() != FORMULA_PIN:
        raise ValueError("The official MSnLib Split A formula table differs from its pinned release")
    table = csv.DictReader(StringIO(gzip.decompress(raw).decode()))
    if table.fieldnames != ["formula", "fold", "n_spectra"]:
        raise ValueError("Unexpected MSnLib Split A formula table schema")
    formulas, spectra = {}, Counter()
    by_fold = {name: set() for name in FOLDS}
    for row in table:
        formula, fold, n = row["formula"], row["fold"], int(row["n_spectra"])
        if formula in formulas or fold not in FOLDS or n <= 0:
            raise ValueError("Unexpected or repeated MSnLib Split A formula entry")
        formulas[formula] = fold
        spectra[fold] += n
        by_fold[fold].add(heavy_composition(formula))
    counts = Counter(formulas.values())
    train, val, test = (by_fold[k] for k in ("train", "val", "test"))
    if ({fold: (counts[fold], spectra[fold]) for fold in FOLDS} != FOLDS
            or (len(train), len(train | val), len(train | val | test)) != (8_396, 9_030, 9_574)):
        raise ValueError("The exact Split A formula, spectrum or heavy-composition census differs")
    return train, val, test


def score_rows(raw, labels):
    ranks = [f"{method}_{view}" for method in METHODS for view in VIEWS]
    fields = {"molecule_id", "source", "scaffold", "donor", "pool_size", "stock_rank",
              "candidate_truth_present", *ranks}
    reader = csv.DictReader(StringIO(raw.decode()))
    if reader.fieldnames is None or len(reader.fieldnames) != len(fields) or set(reader.fieldnames) != fields:
        raise ValueError("Unexpected independent UltraMS rank schema")
    output = []
    for item in reader:
        mid = item["molecule_id"]
        donor = item["donor"] or None
        pool_size, stock = int(item["pool_size"]), int(item["stock_rank"])
        if (mid not in labels or donor is not None and (donor == mid or donor not in labels)
                or not 1 <= pool_size <= 100 or not 0 <= stock <= 25
                or (stock, item["source"], item["scaffold"]) != CONTROL[mid]
                or item["candidate_truth_present"] not in {"True", "False"}):
            raise ValueError(f"Changed scored query, wrong-spectrum donor or authentic stock at {mid}")
        present = item["candidate_truth_present"] == "True"
        values = {field: int(item[field]) if item[field] != "" else None for field in ranks}
        for method in METHODS:
            full, pure, hybrid = (values[f"{method}_{view}"] for view in VIEWS)
            if method == "wrong_spectrum" and donor is None:
                if (full, pure, hybrid) != (None, None, None):
                    raise ValueError(f"Unpaired {mid} has wrong-spectrum ranks")
            elif (None in (full, pure, hybrid) or not 0 <= full <= pool_size or not 0 <= hybrid <= 25
                  or (full > 0) != present or pure != cutoff_rank(full)
                  or (hybrid if 0 < hybrid <= 20 else 0) != (stock if 0 < stock <= 20 else 0)):
                raise ValueError(f"Changed truth-presence, ranking threshold or protected head at {mid}/{method}")
        output.append(dict(molecule_id=mid, source=item["source"], scaffold=item["scaffold"], donor=donor,
                           pool_size=pool_size, stock_rank=stock, candidate_truth_present=present, **values))
    if len(output) != CASES or {row["molecule_id"] for row in output} != labels.keys():
        raise ValueError("The independently scored MassBank 110 roster changed")
    return output


def grade(inputs, out, score_ref, score_seal, formula_blob):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(inputs, score_ref, SCORE_RESULT)
    receipt = json.loads(checked(path, score_seal))
    if (receipt["status"] != "scored" or receipt["cases"] != CASES or receipt["labels_ref"] != LABEL_REF
            or receipt["labels_sha256"] != LABEL_PIN or receipt["query_metadata_sha256"] != QUERIES_PIN
            or receipt["stock_ref"] != BASE_REF or receipt["stock_sha256"] != BASE_STOCK_PIN
            or receipt["candidate_ref"] != DEPTH_REF or receipt["candidate_sha256"] != DEPTH_SHA
            or not re.fullmatch(r"jiyujia/enveda-075-ultrams-mb110-blind(?:-cpu)?/1", receipt["prediction_ref"])
            or not re.fullmatch(r"[0-9a-f]{64}", receipt["prediction_seal_sha256"])):
        raise ValueError("The scored UltraMS result differs from the independently pinned cohort")
    independent = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    labels = {row["molecule_id"]: row for row in independent}
    rows = score_rows(checked(path.with_name(SCORE_ROWS), receipt["rows_sha256"]), labels)
    original_groups = dict(all=rows, paired_wrong=[r for r in rows if r["donor"] is not None],
                           stock_misses=[r for r in rows if r["stock_rank"] == 0],
                           candidate_truth_present=[r for r in rows if r["candidate_truth_present"]])
    if ({name: summarize(group) for name, group in original_groups.items()} != receipt["groups"]
            or len(original_groups["paired_wrong"]) != receipt["paired_wrong_cases"]):
        raise ValueError("The source ranks do not reproduce the independently sealed group scores")
    train, val, test = split_compositions(b64decode(formula_blob, validate=True))
    for row in rows:
        label = labels[row["molecule_id"]]
        truth = identify(label["truth_smiles"])
        if (truth is None or truth[0] != label["candidate_id"]
                or (label["source"], label["scaffold"]) != (row["source"], row["scaffold"])):
            raise ValueError(f"The official heavy-element identity differs at {row['molecule_id']}")
        heavy = truth[1]
        row.update(split_a_train_heavy_present=heavy in train, split_a_val_heavy_present=heavy in val,
                   split_a_test_heavy_present=heavy in test)
    present = [r for r in rows if r["split_a_train_heavy_present"]]
    absent = [r for r in rows if not r["split_a_train_heavy_present"]]
    groups = dict(all=rows, split_a_train_heavy_present=present, split_a_train_heavy_absent=absent,
                  split_a_trainval_heavy_absent=[r for r in absent if not r["split_a_val_heavy_present"]],
                  split_a_train_absent_val_present=[r for r in absent if r["split_a_val_heavy_present"]])
    report = {name: dict(**summarize(group), paired_wrong=summarize([r for r in group if r["donor"] is not None]))
              for name, group in groups.items()}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, score_ref=score_ref, score_sha256=score_seal,
                  source_rows_sha256=receipt["rows_sha256"], rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  labels_ref=LABEL_REF, labels_sha256=LABEL_PIN, query_metadata_sha256=QUERIES_PIN,
                  formula_table=dict(url=FORMULA_URL, sha256=FORMULA_PIN, bytes=FORMULA_BYTES, folds=FOLDS,
                                     distinct_train_heavy=len(train), distinct_trainval_heavy=len(train | val),
                                     distinct_all_heavy=len(train | val | test)),
                  groups=report, scope="Composition exposure in official MSnLib Split A for the selected supervised projection. "
                  "Train composition is the training-fold control. Train-plus-validation absence is the conservative group. "
                  "Composition presence leaves exact identity exposure unknown. Backbone spectrum ancestry, structural scaffold "
                  "overlap and ZINC20 structure-pretraining exposure remain unaudited.")
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({name: summary["cases"] for name, summary in report.items()}, flush=True)


def build(out, score_ref, score_seal, formula_table=FORMULA_TABLE):
    if (score_ref != f"{score.probe.OWNER}/{score.SLUG}/1"
            or not re.fullmatch(r"[0-9a-f]{64}", score_seal or "")):
        raise ValueError("Provide the exact completed UltraMS MassBank 110 score /1 and its SHA-256 seal")
    raw = formula_table.read_bytes()
    split_compositions(raw)
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    constants = {name: globals()[name] for name in
                 ("RESULT", "ROWS", "SCORE_RESULT", "SCORE_ROWS", "FORMULA_URL", "FORMULA_PIN", "FORMULA_BYTES", "FOLDS")}
    constants.update({name: getattr(baseline, name) for name in
                      ("LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_REF", "BASE_STOCK_PIN", "CASES", "SOURCES")})
    constants.update({name: getattr(score.probe, name) for name in ("DEPTH_REF", "DEPTH_SHA", "METHODS")})
    constants.update(CONTROL=baseline.frozen_control(), VIEWS=score.VIEWS, PAIRS=score.PAIRS)
    helpers = score.probe.functions(HERE.parent / "four_arm/retrieval_pilot_score.py",
                                    ["reciprocal", "paired_scaffold_interval"])
    identity = score.probe.functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    source = "\n\n".join((
        "from base64 import b64decode\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n"
        "from hashlib import sha256\nfrom io import StringIO\nfrom math import fsum\nfrom pathlib import Path\n"
        "import csv,gzip,json,random,re,subprocess,sys\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{name}={value!r}" for name, value in constants.items()), identity, helpers,
        *(getsource(fn) for fn in (score.probe.checked, score.probe.mounted, baseline.label_data, score.cutoff_rank,
                                   score.metric, score.comparison, score.summarize, heavy_composition, split_compositions,
                                   score_rows, grade)),
        f"grade(inputs,out,{score_ref!r},{score_seal!r},{b64encode(raw).decode()!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(source)
    mounts = [score_ref, baseline.LABEL_REF]
    metadata = dict(id=f"{score.probe.OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS],
                formula_table_sha256=FORMULA_PIN)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--score-ref", required=True)
    cli.add_argument("--score-seal", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--formula-table", type=Path, default=FORMULA_TABLE)
    print(json.dumps(build(**vars(cli.parse_args()))))
