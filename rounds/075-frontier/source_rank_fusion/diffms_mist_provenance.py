"""核对新版实测 MIST 的训练谱和 MB110 规范化结构交集。"""

import csv
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, deque
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
ASSET_SLUG = "enveda-075-diffms-mist-training-roster"
HOLDOUT_SLUG = "enveda-075b-external-massbank-202611"
FREEZE_SLUG = "enveda-075-diffms-mb110-freeze"
ROSTER_PIN = "815cdd07e8f7ed7a2a99c53c38b78e5b9ea7f1cc03149dbcea82598fe057d11b"
LABEL_PIN = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
QUERY_PIN = "74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5"
RELEASE = {
    "msg_compact.tar.gz": "a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35",
    "msg_all.tar.gz": "f8665e6a3be019ddb6adaa5f87bc670634d4bb5965fdd3e583bd81918008463c",
}
EXPECTED = {"train": 194119, "val": 19429}
TRAINING_ROSTER = "mist_msg_training_roster.tsv.gz"
ASSET_SEAL = "mist_msg_training_roster.json"
ELIGIBLE = "diffms_mb110_mist_eligible.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name, destination):
    url = f"https://zenodo.org/api/records/23303289/files/{name}/content"
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "enveda-mist-roster-audit/1"})
            sha = hashlib.sha256()
            with urlopen(request, timeout=120) as response, destination.open("wb") as stream:
                while chunk := response.read(4 * 1024 * 1024):
                    sha.update(chunk)
                    stream.write(chunk)
            if sha.hexdigest() != RELEASE[name]:
                raise ValueError(f"Author archive digest mismatch for {name}")
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(4 * (attempt + 1))


def read_roster_archive(path):
    tables = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            if name.endswith("/msg_all/labels.tsv") or name == "msg_all/labels.tsv":
                tables["labels"] = tar.extractfile(member).read()
            elif name.endswith("/msg_all/splits/split.tsv") or name == "msg_all/splits/split.tsv":
                tables["split"] = tar.extractfile(member).read()
    return tables


def compact_rows(path):
    data = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            for fold in EXPECTED:
                if fold not in parts:
                    continue
                name = parts[-1]
                if name in {"names.npy", "structure_ids.npy"}:
                    values = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
                    part = parts[-2]
                    data.setdefault((fold, part), {})[name] = values
    counts = Counter()
    records = {}
    for (fold, _), part in sorted(data.items()):
        for name, identity in zip(part["names.npy"], part["structure_ids.npy"], strict=True):
            source = str(name).split("_collision ", 1)[0]
            if len(identity) != 14 or records.setdefault(source, (fold, str(identity))) != (fold, str(identity)):
                raise ValueError("Conflicting training membership in portable cache")
            counts[fold] += 1
    if counts != EXPECTED:
        raise ValueError(f"Unexpected released train/validation counts: {counts}")
    return records


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def stage():
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        compact = root / "msg_compact.tar.gz"
        original = root / "msg_all.tar.gz"
        fetch(compact.name, compact)
        membership = compact_rows(compact)
        print(f"Portable train/val cache matched {len(membership):,} source IDs", flush=True)
        fetch(original.name, original)
        source_tables = read_roster_archive(original)
    source = csv.DictReader(io.StringIO(source_tables["labels"].decode()), delimiter="\t")
    source_folds = csv.DictReader(io.StringIO(source_tables["split"].decode()), delimiter="\t")
    labels = {row["spec"]: row for row in source}
    folds = {row["name"]: row["split"] for row in source_folds}
    path = OUTPUT / TRAINING_ROSTER
    with path.open("wb") as binary, gzip.GzipFile(fileobj=binary, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, delimiter="\t", lineterminator="\n")
            writer.writerow(("spec", "fold", "inchikey14", "smiles"))
            for name, (fold, identity) in sorted(membership.items()):
                label = labels[name]
                if label["inchikey"][:14] != identity or folds[name] != fold:
                    raise ValueError("Portable feature row does not match author labels/folds")
                writer.writerow((name, fold, identity, label["smiles"]))
    report = {"status": "sealed", "author_inputs": RELEASE, "feature_rows": EXPECTED,
              "source_rows": len(membership), "source_id_uses_massbank_format": sum(name.startswith("MSBNK-") for name in membership),
              "roster_sha256": digest(path), "holdout_mounted": False}
    write_json(ASSET_SEAL, report)
    print(json.dumps(report), flush=True)


def mounted(slug, name):
    paths = {path.resolve() for path in INPUT.rglob(name) if slug in path.parts}
    path, = paths
    return path


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Frozen input digest mismatch: {path.name}")
    return path


def topology_signature(molecule):
    elements, neighbors = Counter(), {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        elements[atom.GetAtomicNum()] += 1
        neighbors[atom.GetIdx()] = {other.GetIdx() for other in atom.GetNeighbors() if other.GetAtomicNum() != 1}
    leaves = deque(index for index, adjacent in neighbors.items() if len(adjacent) < 2)
    while leaves:
        index = leaves.popleft()
        if index not in neighbors:
            continue
        for other in neighbors.pop(index):
            neighbors[other].remove(index)
            if len(neighbors[other]) < 2:
                leaves.append(other)
    # Tautomerization changes bond orders and hydrogen placement but preserves heavy-atom adjacency.
    # A generic Murcko scaffold can retain exocyclic terminals, which the degree reduction removes.
    return tuple(sorted(elements.items())), tuple(sorted(len(adjacent) for adjacent in neighbors.values()))


def audit():
    import pyarrow.parquet as pq
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    tags = set(sys_tags())
    wheels = {path.resolve() for path in INPUT.rglob("rdkit-2026.3.3-*.whl")
              if tags & parse_wheel_filename(path.name)[3]}
    wheel, = wheels
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)], check=True)
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected exact competition identity normalizer")
    RDLogger.DisableLog("rdApp.*")
    tautomer = rdMolStandardize.TautomerEnumerator()

    def identity(mol):
        Chem.RemoveStereochemistry(mol)
        mol = tautomer.Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)[:14]
        if len(key) != 14:
            raise ValueError("Missing normalized structural identifier")
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return key, Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else ""

    frozen = json.loads(checked(mounted(FREEZE_SLUG, "diffms_mb110_roster.json"), ROSTER_PIN).read_bytes())
    assets = json.loads(mounted(ASSET_SLUG, ASSET_SEAL).read_bytes())
    if assets["author_inputs"] != RELEASE or assets["feature_rows"] != EXPECTED:
        raise ValueError("Wrong author artifacts mounted for overlap audit")
    train_file = checked(mounted(ASSET_SLUG, TRAINING_ROSTER), assets["roster_sha256"])
    with gzip.open(train_file, "rt") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    source_names = {row["spec"].upper() for row in rows}
    raw_ids = {row["inchikey14"] for row in rows}
    queries = pq.read_table(checked(mounted(HOLDOUT_SLUG, "pipeline_queries.parquet"), QUERY_PIN),
                            columns=["molecule_id", "spectrum_id"]).to_pylist()
    labels = pq.read_table(checked(mounted(HOLDOUT_SLUG, "labels.parquet"), LABEL_PIN),
                           columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    seen_accessions = {row["molecule_id"] for row in queries if row["spectrum_id"].upper() in source_names}
    if len(labels) != 110 or len(frozen) != 98 or len(queries) != 170:
        raise ValueError("Frozen roster changed before overlap scoring")
    held = {}
    held_elements, held_cores = set(), set()
    for row in labels:
        mid = row["molecule_id"]
        if mid not in frozen:
            continue
        molecule = Chem.MolFromSmiles(row["truth_smiles"])
        if molecule is None:
            raise ValueError("Invalid held structure")
        elements, core = topology_signature(molecule)
        original = Chem.MolToInchiKey(molecule)[:14]
        key, scaffold = identity(molecule)
        if key != row["candidate_id"]:
            raise ValueError("Competition normalization differs from frozen label")
        held[mid] = (original, key, scaffold)
        held_elements.add(elements)
        held_cores.add(core)
    norm_ids, scaffolds, normalized_count = set(), set(), 0
    for smiles in sorted({row["smiles"] for row in rows}):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError("Invalid training structure")
        elements, core = topology_signature(molecule)
        if elements not in held_elements and core not in held_cores:
            continue
        key, scaffold = identity(molecule)
        norm_ids.add(key)
        scaffolds.add(scaffold)
        normalized_count += 1
    print(f"Normalized {normalized_count:,} structures that can share an identity or scaffold signature", flush=True)
    counts = Counter()
    eligible = []
    for mid, (original, key, scaffold) in held.items():
        exposed = mid in seen_accessions or key in norm_ids or original in raw_ids
        if exposed:
            counts["spectrum_or_structure_overlap"] += 1
        elif scaffold in scaffolds:
            counts["scaffold_overlap_only"] += 1
        else:
            eligible.append(mid)
    report = {"status": "sealed", "train_validation_source_ids": len(source_names),
              "train_validation_raw_structures": len(raw_ids), "normalized_comparison_structures": normalized_count,
              "normalized_comparison_scaffolds": len(scaffolds),
              "accessions_directly_comparable": assets["source_id_uses_massbank_format"],
              "direct_accession_overlaps": len(seen_accessions), "eligible": len(eligible),
              "frozen_cases": len(frozen), "counts": counts, "roster_sha256": ROSTER_PIN,
              "training_roster_sha256": assets["roster_sha256"], "labels_exported": False}
    write_json(ELIGIBLE, sorted(eligible))
    report["eligible_sha256"] = digest(OUTPUT / ELIGIBLE)
    write_json("diffms_mb110_mist_provenance.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if any(INPUT.rglob(ASSET_SEAL)):
        audit()
    else:
        stage()
