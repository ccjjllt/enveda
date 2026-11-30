"""Score structure exposure for the frozen NP234 transfer cohort against public CANOPUS folds."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from np234_transfer_freeze import HERE, OWNER, emit, file_sha, mounted, pinned


REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-np234-transfer-canopus-exposure"
FOLDS = ("train", "val", "test")


def overlap(out, labels_slug, labels_pin, asset_slug, asset_pin):
    from rdkit import Chem, RDLogger
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    source = mounted(labels_slug, "np234_transfer_label_seal.json")
    label_seal = json.loads(pinned(source, labels_pin).read_bytes())
    labels = json.loads(pinned(source.with_name("np234_transfer_labels.json"), label_seal["labels_sha256"]).read_bytes())
    path = mounted(asset_slug, "canopus_release_audit_seal.json")
    asset = json.loads(pinned(path, asset_pin).read_bytes())
    folds = json.loads(pinned(path.with_name("public_canopus_structure_folds.json"), asset["public_folds_sha256"]).read_bytes())
    if (asset["status"] != "sealed" or set(folds) != set(FOLDS) or label_seal["status"] != "sealed"
            or len(labels) != label_seal["identities"]):
        raise ValueError("Unexpected training-fold or label provenance")

    official, raw = {}, {}
    for name in FOLDS:
        entries = folds[name]["mapped_structures"]
        available = set()
        for smiles, raw_key in entries:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and Chem.MolToInchiKey(mol)[:14] == raw_key:
                available.add(identify(smiles))
        official[name] = available - {None}
        raw[name] = set(folds[name]["raw"])
        if len(raw[name]) != asset["diagnostics"][name]["structures"] or not official[name]:
            raise ValueError(f"Missing pinned compact release structure roster in {name}")

    reports = {}
    for mid, label in labels.items():
        keys = {identify(s) for s in label["equivalent_source_smiles"]}
        fixed = (label["official_identity"][0], tuple(map(tuple, label["official_identity"][1])))
        if keys != {fixed}:
            raise ValueError("Separate label set differs from the frozen NP234 identity")
        raw_keys = set(label["raw_connectivity"])
        row = {}
        for f in FOLDS:
            row[f] = dict(official=bool(keys & official[f]), raw=bool(raw_keys & raw[f]))
            row[f]["either"] = any(row[f].values())
        row["listed_in_train_or_validation"] = row["train"]["either"] or row["val"]["either"]
        reports[mid] = row

    output = out / "np234_canopus_exposure.json"
    emit(output, reports)
    matched = sum(row["listed_in_train_or_validation"] for row in reports.values())
    seal = dict(status="scored", asset_seal_sha256=asset_pin, labels_seal_sha256=labels_pin,
                queries_sha256=label_seal["queries_sha256"], identities=len(reports),
                fold_sizes={f: dict(official=len(official[f]), raw=len(raw[f])) for f in FOLDS},
                overlap={f: {k: sum(r[f][k] for r in reports.values()) for k in ("official", "raw", "either")} for f in FOLDS},
                listed_in_train_or_validation=matched, absent_from_train_and_validation=len(reports)-matched,
                exposure_sha256=file_sha(output),
                scope="Structure membership in the authors' published compact CANOPUS folds, at raw InChI connectivity and official competition identity mapped through source SMILES with verified raw InChI connectivity. Checkpoint training provenance is a separate question. Use only when scoring frozen predictions.")
    emit(out / "np234_canopus_exposure_seal.json", seal)
    print(json.dumps(seal, sort_keys=True), flush=True)


def build(out):
    np234 = json.loads((REFS / "075-np234-transfer-freeze-2026-11-28.json").read_bytes())
    release = json.loads((REFS / "075-canopus-compact-release-audit-2026-11-28.json").read_bytes())
    if np234.get("status") != "FROZEN" or release.get("status") != "FROZEN":
        raise ValueError("Two independently frozen inputs are required before scoring exposure")
    label_ref, asset_ref = np234["labels"], release["publication"]
    label_pin, asset_pin = np234["labels_seal_sha256"], release["seal_sha256"]
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    script = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
    packed, pin = common["pack"](script)
    functions = "\n".join(getsource(f) for f in (file_sha, mounted, pinned, emit, overlap))
    body = f"""program=zlib.decompress(base64.b64decode({packed!r}))
if sha256(program).hexdigest()!={pin!r}:
    raise ValueError('Changed official identity implementation')
(tmp/'c39_request_cache.py').write_bytes(program)
sys.path.insert(0,str(tmp))
overlap(out,{label_ref.split('/')[1]!r},{label_pin!r},{asset_ref.split('/')[1]!r},{asset_pin!r})
"""
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import file_digest,sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
FOLDS={FOLDS!r}
{functions}
with tempfile.TemporaryDirectory(prefix='np234-canopus-exposure-') as scratch:
    tmp=Path(scratch)
{indent(body, '    ')}"""
    compile(source, SLUG, "exec")
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=[label_ref, asset_ref])
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
