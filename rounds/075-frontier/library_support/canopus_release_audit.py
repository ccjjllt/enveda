"""Audit CANOPUS compact structure membership against the author's pinned source data."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from textwrap import indent

from np234_transfer_freeze import OWNER, emit, file_sha, pinned


SLUG = "enveda-075-canopus-compact-release-audit"
ZENODO = "https://zenodo.org/records/23303289/files/"
SOURCE = "canopus_all.tar.gz"
COMPACT = "canopus_compact.tar.gz"
PINS = {SOURCE: "32bbe0206c80583feadea4f3b02db2115c74dc62fa030a8deba516b03d27d484",
        COMPACT: "a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8"}
FOLDS = ("train", "val", "test")


def download(directory, name):
    import requests

    path = directory / name
    with requests.get(ZENODO + name, timeout=(30, 90), stream=True) as response:
        response.raise_for_status()
        with path.open("wb") as stream:
            for piece in response.iter_content(1 << 20):
                stream.write(piece)
    return pinned(path, PINS[name])


def archive_members(tar):
    return {member.name.removeprefix("./"): member for member in tar.getmembers() if member.isfile()}


def audit(out, temp):
    from collections import Counter, defaultdict
    import csv
    from io import BytesIO, StringIO
    import re
    import tarfile

    import numpy as np

    source = download(temp, SOURCE)
    compact = download(temp, COMPACT)
    with tarfile.open(source, "r:gz") as tar:
        files = archive_members(tar)
        original = tar.extractfile(files["data/canopus_all/labels.tsv"]).read()
        split = tar.extractfile(files["data/canopus_all/splits/source_splits/canopus_hplus_100_0.tsv"]).read()
    labels = defaultdict(set)
    by_raw = defaultdict(set)
    for row in csv.DictReader(StringIO(original.decode()), delimiter="\t"):
        key = row["inchikey"].split("-", 1)[0]
        if re.fullmatch("[A-Z]{14}", key):
            labels[row["spec"]].add(key)
            if row["smiles"]:
                by_raw[key].add(row["smiles"])
    assignments = defaultdict(set)
    for item in csv.DictReader(StringIO(split.decode()), delimiter="\t"):
        assignments[item["name"]].add(item["split"])

    panels, diagnostics = {}, {}
    with tarfile.open(compact, "r:gz") as tar:
        members = archive_members(tar)
        for fold in FOLDS:
            prefix = f"data/compact/canopus/{fold}/"
            manifest = json.load(tar.extractfile(members[prefix + "manifest.json"]))
            if (manifest["split"] != fold or manifest["dataset_name"] != "canopus_all"
                    or manifest["fingerprint"] != "Morgan radius=2 fpSize=4096 includeChirality=false"
                    or manifest["source_contract"]["source_type"] != "real"):
                raise ValueError("Not the announced real CANOPUS feature contract")
            counts, keys, used_names = Counter(), set(), set()
            per_split = Counter()
            for part in manifest["parts"]:
                root = prefix + part["path"] + "/"
                names, structure_ids = [np.load(BytesIO(tar.extractfile(members[root + n + ".npy"]).read()), allow_pickle=False)
                                         for n in ("names", "structure_ids")]
                if names.shape != (part["rows"],) or structure_ids.shape != names.shape:
                    raise ValueError("Compact array row count differs from the manifest")
                for name, key in zip(names.tolist(), structure_ids.tolist(), strict=True):
                    if not isinstance(name, str) or not re.fullmatch("[A-Z]{14}", key):
                        raise ValueError("Invalid spectrum or connectivity identifier in compact CANOPUS")
                    if name in used_names:
                        raise ValueError("Repeated spectrum identifier within one compact fold")
                    used_names.add(name)
                    keys.add(key)
                    counts["same_source_spectrum_connectivity"] += key in labels.get(name, ())
                    counts["source_spectrum_present"] += name in labels
                    f = assignments.get(name, set())
                    counts["same_source_spectrum_fold"] += fold in f
                    if key in labels.get(name, ()) and fold in f:
                        counts["same_source_spectrum_fold_and_connectivity"] += 1
                    per_split["|".join(sorted(f)) or "unlisted"] += 1
            if len(used_names) != manifest["rows"] or not keys:
                raise ValueError("Compact fold was not read in full")
            entries = sorted((s, k) for k in keys for s in by_raw.get(k, ()))
            panels[fold] = dict(raw=sorted(keys), mapped_structures=entries)
            diagnostics[fold] = dict(rows=len(used_names), structures=len(keys),
                                     structures_without_source_smiles=len(keys - by_raw.keys()),
                                     source_assignment=dict(per_split), source_same_name=dict(counts),
                                     compact_manifest_source_sha256=manifest["source_manifest_sha256"])
    output = out / "public_canopus_structure_folds.json"
    emit(output, panels)
    seal = dict(status="sealed", public_folds_sha256=file_sha(output), downloads=PINS,
                source_labels_sha256=sha256(original).hexdigest(), source_split_sha256=sha256(split).hexdigest(),
                diagnostics=diagnostics,
                scope="Compact feature archive structure IDs prove presence in the published fold. The source TSV provides SMILES for matching connectivity and an independent same-name consistency audit. These files do not embed the training inputs of a particular model checkpoint.")
    emit(out / "canopus_release_audit_seal.json", seal)
    print(json.dumps(seal, sort_keys=True), flush=True)


def build(out):
    helpers = "\n".join(getsource(f) for f in (file_sha, pinned, emit, download, archive_members, audit))
    source = f"""from hashlib import file_digest,sha256
import json,tempfile
from pathlib import Path
ZENODO={ZENODO!r}
SOURCE={SOURCE!r}
COMPACT={COMPACT!r}
PINS={PINS!r}
FOLDS={FOLDS!r}
{helpers}
with tempfile.TemporaryDirectory(prefix='canopus-public-folds-') as tmp:
    audit(Path('/kaggle/working'),Path(tmp))
"""
    compile(source, SLUG, "exec")
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[], competition_sources=[])
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args().out)
