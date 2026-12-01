"""Evaluate a train-only formula-to-SAFE-length prior for the public FRIGID decoder."""

import argparse
import csv
import gzip
from hashlib import file_digest
from inspect import getsource
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from pluskal_v80_acquisition_archive import write_package


OWNER = "jiyujia"
SLUG = "enveda-075-frigid-msg-train-length"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
ROSTER = f"{OWNER}/enveda-075-diffms-mist-training-roster/1"
ROSTER_PIN = "4e9b65cbdd6be420bf1e4461797fe3acce64501f150d8390eddf1ea16a73e29c"
ASSETS = f"{OWNER}/enveda-075-frigid-revised-assets/1"
ASSET_PIN = "04e5aeffe2edabdcf305218c9c3cae91c708d2a8d1f6700ba3a418a228abaca5"
DEPENDENCIES = f"{OWNER}/enveda-075-frigid-offline-deps/2"
DEPS_PIN = "e724a654a9555b76ac6e403156b64b3ddcca1f79f9f461b8ee507f06f3d05aaf"
FEATURES = ("As", "B", "Br", "C", "Cl", "F", "H", "I", "N", "O", "P", "S", "Se", "Si")
QUANTILES = (0.025, 0.1, 0.225, 0.375, 0.625, 0.775, 0.9, 0.975)
OLD_FACTORS = (0.95, 1.2, 1.45, 1.7, 2.0, 2.3, 2.65, 3.0)
OUTPUT = "frigid_msg_train_length.json"
MODEL = "frigid_msg_train_length.joblib"


def checked(path, pin):
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != pin:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


def mounted(ref, name):
    slug = ref.split("/")[1]
    path, = (p for p in Path("/kaggle/input").rglob(name) if slug in p.parts)
    return path


def prepare_runtime():
    wheel_seal = checked(mounted(DEPENDENCIES, "frigid_offline_wheels.json"), DEPS_PIN)
    manifest = json.loads(wheel_seal.read_bytes())
    if manifest["status"] != "verified" or manifest["input_data"]:
        raise ValueError("Unexpected FRIGID wheelhouse receipt")
    wheel_dir = wheel_seal.parent / "frigid_wheels"
    if {p.name for p in wheel_dir.glob("*.whl")} != set(manifest["files"]):
        raise ValueError("Unexpected FRIGID wheelhouse inventory")
    with TemporaryDirectory(prefix="frigid-length-deps-") as tmp:
        wheels = [str(checked(wheel_dir / name, pin)) for name, pin in manifest["files"].items()]
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--disable-pip-version-check", "--target", tmp, *wheels], check=True)
        env = {**os.environ, "PYTHONPATH": tmp, "PYTHONNOUSERSITE": "1", "FRIGID_LENGTH_READY": "1",
               "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
               "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        subprocess.run([sys.executable, __file__], env=env, check=True)


def report_grid(values, grids):
    import numpy as np

    gaps = np.min(np.abs(grids - values[:, None]), axis=1)
    return {"cases": len(values), "exact_length_fraction": float(np.mean(gaps == 0)),
            "within_2_length_fraction": float(np.mean(gaps <= 2)),
            "nearest_length_mae": float(gaps.mean()),
            "covers_range_fraction": float(np.mean((grids.min(axis=1) <= values) & (values <= grids.max(axis=1)))),
            "average_sample_length": float(grids.mean()),
            "average_max_sample_length": float(grids.max(axis=1).mean())}


def measure():
    from collections import Counter
    import joblib
    import numpy as np
    import safe
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sklearn.ensemble import HistGradientBoostingRegressor
    from safe.tokenizer import SAFETokenizer

    began = monotonic()
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the frozen chemistry wheel")
    RDLogger.DisableLog("rdApp.*")
    seal_path = checked(mounted(ASSETS, "frigid_revised_assets.json"), ASSET_PIN)
    asset = json.loads(seal_path.read_bytes())
    base = seal_path.parent
    for name, file in asset["files"].items():
        if name.startswith("frigid-tokenizer/"):
            checked(base / name, file["sha256"])
    repository_cache = Path("/tmp/frigid-msg-train-length") / "models--datamol-io--safe-gpt"
    revision = asset["tokenizer_revision"]
    (repository_cache / "refs").mkdir(parents=True, exist_ok=True)
    (repository_cache / "snapshots").mkdir(exist_ok=True)
    (repository_cache / "refs" / "main").write_text(revision)
    (repository_cache / "snapshots" / revision).symlink_to(base / "frigid-tokenizer", target_is_directory=True)
    tokenizer = SAFETokenizer.from_pretrained("datamol-io/safe-gpt", cache_dir=str(repository_cache.parent),
                                              local_files_only=True).get_pretrained()
    tokenizer.add_tokens(["<", ">"])
    converter = safe.SAFEConverter(ignore_stereo=True)
    tautomer = rdMolStandardize.TautomerEnumerator()
    path = checked(mounted(ROSTER, "mist_msg_training_roster.tsv.gz"), ROSTER_PIN)
    unique = {"train": {}, "val": {}}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["fold"] not in unique:
                raise ValueError("MSG test structures must never enter length estimation")
            unique[row["fold"]].setdefault(row["inchikey14"], row["smiles"])
    if unique["train"].keys() & unique["val"].keys():
        raise ValueError("The original train and val identities overlap")

    prepared = {}
    for fold, rows in unique.items():
        entries, rejects = [], Counter()
        for smiles in rows.values():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                rejects["invalid_or_non_neutral"] += 1
                continue
            Chem.RemoveStereochemistry(mol)
            formula = rdMolDescriptors.CalcMolFormula(mol)
            counts = {symbol: int(n or "1") for symbol, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}
            if not counts or not counts.keys() <= set(FEATURES):
                rejects["unsupported_formula"] += 1
                continue
            try:
                encoded = converter.encoder(Chem.MolToSmiles(mol), allow_empty=True)
                length = len(tokenizer.encode(encoded)) if encoded else 0
                heavy = mol.GetNumHeavyAtoms()
                canon = tautomer.Canonicalize(mol)
                identity = Chem.MolToInchiKey(canon)[:14]
                core = MurckoScaffold.GetScaffoldForMol(canon)
                scaffold = (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else None)
            except Exception:
                rejects["feature_extraction_failed"] += 1
                continue
            if not 4 <= length <= 256 or len(identity) != 14:
                rejects["invalid_length_or_identity"] += 1
                continue
            entries.append((identity, scaffold, tuple(counts.get(e, 0) for e in FEATURES), length, heavy))
        prepared[fold] = (entries, dict(rejects))
        print(fold, "unique", len(rows), "prepared", len(entries), "rejected", dict(rejects), flush=True)

    train = {entry[0]: entry for entry in prepared["train"][0]}
    val = {entry[0]: entry for entry in prepared["val"][0] if entry[0] not in train}
    if len(train) < 2000 or len(val) < 300:
        raise ValueError("Insufficient author train/val length coverage")
    x_train = np.array([v[2] for v in train.values()])
    y_train = np.array([v[3] for v in train.values()])
    # No validation features or labels enter any of the fixed-budget estimators.
    models = [HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=120,
                                           max_leaf_nodes=15, early_stopping=False,
                                           random_state=20261201).fit(x_train, y_train) for q in QUANTILES]
    out = Path("/kaggle/working")
    model_path = out / MODEL
    joblib.dump({"features": FEATURES, "quantiles": QUANTILES, "models": models}, model_path, compress=3)
    x_val = np.array([v[2] for v in val.values()])
    y_val = np.array([v[3] for v in val.values()])
    heavy = np.array([v[4] for v in val.values()])
    old = np.clip(np.rint(heavy[:, None] * OLD_FACTORS) + 2, 10, 256).astype(int)
    estimated = np.column_stack([m.predict(x_val) for m in models])
    new = np.clip(np.sort(np.rint(estimated), axis=1), 4, 256).astype(int)
    known_cores = {v[1] for v in train.values() if v[1]}
    masks = {"all_identity_disjoint": np.ones(len(val), dtype=bool),
             "scaffold_disjoint": np.array([v[1] is not None and v[1] not in known_cores for v in val.values()])}
    scores = {name: {"legacy_grid": report_grid(y_val[mask], old[mask]),
                     "train_only_quantile_grid": report_grid(y_val[mask], new[mask])}
              for name, mask in masks.items() if mask.any()}
    with model_path.open("rb") as handle:
        model_pin = file_digest(handle, "sha256").hexdigest()
    result = {"status": "validated_length_only", "train": len(train), "val_identity_disjoint": len(val),
              "val_discarded_normalized_identity": len({v[0] for v in prepared["val"][0]} & train.keys()),
              "rejected": {key: prepared[key][1] for key in prepared}, "scores": scores,
              "model_sha256": model_pin, "author_roster_sha256": ROSTER_PIN, "width": 8,
              "train_folds": ["train"], "validation_folds": ["val"], "test_folds": [],
              "structure_generation": False, "competition_submission": False,
              "elapsed_seconds": monotonic() - began}
    (out / OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


def package(out):
    names = ("ROSTER", "ROSTER_PIN", "ASSETS", "ASSET_PIN", "DEPENDENCIES", "DEPS_PIN",
             "FEATURES", "QUANTILES", "OLD_FACTORS", "OUTPUT", "MODEL")
    imports = ("import csv, gzip, json, os, re, subprocess, sys\nfrom hashlib import file_digest\n"
               "from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic")
    code = "\n\n".join((imports, "\n".join(f"{name} = {globals()[name]!r}" for name in names),
                        *(getsource(f) for f in (checked, mounted, prepare_runtime, report_grid, measure)),
                        'measure() if os.environ.get("FRIGID_LENGTH_READY") == "1" else prepare_runtime()')) + "\n"
    compile(code, SLUG, "exec")
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False,
                dataset_sources=[], kernel_sources=[ASSETS, DEPENDENCIES, ROSTER], competition_sources=[],
                model_sources=[], docker_image=IMAGE)
    return write_package(out, meta, code.encode(), {"output": OUTPUT, "mode": "train_only_length"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().out)))
