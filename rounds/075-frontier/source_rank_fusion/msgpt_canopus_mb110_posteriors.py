"""Audit public CANOPUS training data, freeze an external roster, and seal spectral fingerprints."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


INPUT, OUTPUT = Path("/kaggle/input"), Path("/kaggle/working")
ASSET = "jiyujia/enveda-075-whuf-catalog-mist-noaug-assets/3"
ASSET_SHA = "bc9bfd67304f354dc4d1d794f6e4536aacc2e6f5c7212ae489e7a87f1bdb1866"
CANOPUS_MODEL_SHA = "ff1f6897ca3b77eeed5ee17efc46ede61f80db0579bf028fffb85b86cb07752c"
AUTHOR_REV = "48e339be6535546c87ba4f6b81a0f787c2e4ac40"
AUTHOR_SOURCE_SHA = "32bbe0206c80583feadea4f3b02db2115c74dc62fa030a8deba516b03d27d484"
COMPACT_SHA = "a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8"
FOLDS_SHA = "1a2d6c559c4008af0c30e8c0230b0625f8c59c4cb31530dc83d666d3f287f09b"
FOLD_ROWS = {"train": 6810, "val": 401, "test": 819}
FROZEN = "jiyujia/enveda-075-diffms-mb110-freeze/1"
FROZEN_SHA = "815cdd07e8f7ed7a2a99c53c38b78e5b9ea7f1cc03149dbcea82598fe057d11b"
LABELS = "jiyujia/enveda-075b-external-massbank-202611/1"
LABEL_SHA = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
QUERY = "jiyujia/enveda-075-mb110-native-ce-query/1"
QUERY_SHA = "626d355e2c682172f9e49d5e0d6bc1153f56a10a3fef593c8de7919a20dfb7b0"
SOURCE = "jiyujia/enveda-075-canopus-msms-source-audit/1"
ORIGIN = "jiyujia/enveda-075-canopus-public-source-join/1"
COMPACT_LINK = "jiyujia/enveda-075-canopus-public-compact-link/1"
OVERLAP = "jiyujia/enveda-075-canopus-mb110-overlap/1"
POSTERIOR = "jiyujia/enveda-075-canopus-mb110-posteriors/1"
METRIC = "metric/rdkit-2026-3-3-wheel/1"
SOURCE_SEAL = "canopus_msms_source_audit.json"
ORIGIN_SEAL = "canopus_public_source_join.json"
COMPACT_LINK_SEAL = "canopus_public_compact_link.json"
OVERLAP_SEAL = "canopus_mb110_provenance.json"
ELIGIBLE = "canopus_mb110_eligible.json"
POSTERIOR_SEAL = "canopus_mb110_posteriors.json"
POSTERIOR_FILE = "canopus_mb110_posteriors.npz"
VIEWS = ("measured", "shifted", "matched_wrong", "cls_only")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(ref, name, pin=None):
    path, = {p.resolve() for p in INPUT.rglob(name) if ref.split("/")[1] in p.parts}
    if pin and digest(path) != pin:
        raise ValueError(f"Wrong exact artifact: {ref}/{name}")
    return path


def emit(name, report):
    path = OUTPUT / name
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return digest(path)


def prepare_rdkit():
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    tags = set(sys_tags())
    wheel, = {p.resolve() for p in INPUT.rglob("rdkit-2026.3.3-*.whl") if tags & parse_wheel_filename(p.name)[3]}
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the exact metric chemistry runtime")


def public_download(url, path, pin=None):
    from shutil import copyfileobj
    from urllib.request import Request, urlopen
    from time import sleep

    alternate = url
    if url.startswith("https://zenodo.org/api/records/") and url.endswith("/content"):
        alternate = url.replace("/api/records/", "/records/").removesuffix("/content") + "?download=1"
    problem = None
    for endpoint in (url, alternate, url, alternate):
        try:
            request = Request(endpoint, headers={"User-Agent": "enveda-casmi-corpus-audit/1",
                                                 "Cache-Control": "no-cache"})
            with urlopen(request, timeout=180) as stream, path.open("wb") as out:
                copyfileobj(stream, out)
            if pin and digest(path) != pin:
                raise ValueError(f"Author archive fingerprint mismatch ({path.stat().st_size} bytes)")
            return path
        except (OSError, ValueError) as error:
            problem = error
            sleep(3)
    raise RuntimeError(f"Public source could not be downloaded with expected integrity: {problem}")


def source_audit():
    import re
    import shutil
    import tarfile
    import h5py
    import numpy as np

    def fetch(root, name, pin):
        return public_download(f"https://zenodo.org/api/records/23303289/files/{name}/content", root / name, pin)

    with TemporaryDirectory(prefix="canopus-source-") as raw:
        root = Path(raw)
        with tarfile.open(fetch(root, "canopus_all.tar.gz", AUTHOR_SOURCE_SHA), "r:gz") as archive:
            files = {Path(m.name).name: m for m in archive.getmembers() if m.isfile()}
            labels = archive.extractfile(files["labels.tsv"]).read()
            split = archive.extractfile(files["canopus_hplus_100_0.tsv"]).read()
            hdf_path = root / "spec_files.hdf5"
            with archive.extractfile(files["spec_files.hdf5"]) as source, hdf_path.open("wb") as output:
                shutil.copyfileobj(source, output)
        labels = {r["spec"]: r for r in csv.DictReader(io.StringIO(labels.decode()), delimiter="\t")}
        splits = {r["name"]: r["split"] for r in csv.DictReader(io.StringIO(split.decode()), delimiter="\t")}
        compact = fetch(root, "canopus_compact.tar.gz", COMPACT_SHA)
        states, binding = {}, {}
        with tarfile.open(compact, "r:gz") as archive:
            files = {m.name.removeprefix("./"): m for m in archive.getmembers() if m.isfile()}
            for fold, expected in FOLD_ROWS.items():
                base = f"data/compact/canopus/{fold}/"
                manifest = json.load(archive.extractfile(files[base + "manifest.json"]))
                counts, sources = Counter(), set()
                for part in manifest["parts"]:
                    prefix = base + part["path"] + "/"
                    names = np.load(io.BytesIO(archive.extractfile(files[prefix + "names.npy"]).read()), allow_pickle=False)
                    keys = np.load(io.BytesIO(archive.extractfile(files[prefix + "structure_ids.npy"]).read()), allow_pickle=False)
                    for name, key in zip(names.tolist(), keys.tolist(), strict=True):
                        source, _, _ = name.rpartition("_collision ")
                        row = labels.get(source, {})
                        if splits.get(source) != fold or row.get("inchikey", "")[:14] != key:
                            raise ValueError("A released real feature could not be bound to its raw source")
                        sources.add(source)
                        counts[row.get("dataset") or "not_declared"] += 1
                if sum(counts.values()) != expected:
                    raise ValueError("Released real-only fold changed")
                states[fold] = sources
                binding[fold] = dict(rows=expected, unique_sources=len(sources), declared_datasets=counts)
        keywords = Counter()
        accession = Counter()
        relevant = {row for fold in ("train", "val") for row in states[fold]}
        with h5py.File(hdf_path) as hdf:
            for key in sorted(relevant):
                if key + ".ms" not in hdf:
                    raise ValueError("Expected exact same author spectrum archive")
                item = hdf[key + ".ms"][()]
                text = item.decode(errors="replace") if isinstance(item, bytes) else str(item)
                metadata = "\n".join(line for line in text.splitlines() if line.startswith((">", "#")))
                gnps = bool(re.search(r"gnps|CCMSLIB", metadata, flags=re.I))
                nist = bool(re.search(r"\bNIST(?:[ -]?\d{2,4})?\b", metadata, flags=re.I))
                accession["gnps_metadata"] += gnps
                accession["nist_metadata"] += nist
                accession["gnps_source_name"] += bool(re.search(r"GNPS|CCMSLIB", key, flags=re.I))
                for line in metadata.splitlines():
                    key_match = re.match(r"[>#]+\s*([\w-]+)", line)
                    if key_match and re.search(r"gnps|CCMSLIB|NIST", line, flags=re.I):
                        keywords[key_match.group(1)] += 1
    report = dict(status="verified_source_audit", from_scratch_real_only_author_recipe=True,
                  model_sha256=CANOPUS_MODEL_SHA, archive_sha256=AUTHOR_SOURCE_SHA, compact_sha256=COMPACT_SHA,
                  fold_binding=binding, train_val_sources=len(relevant),
                  accession_metadata=accession, metadata_keys_with_provenance=keywords,
                  evidence={
                      "training_recipe": "https://raw.githubusercontent.com/coleygroup/MIST/main/configs/noaug/canopus.yaml",
                      "data_origin": "https://github.com/samgoldman97/mist/blob/main_v2/README.md#downloading-and-preparing-paired-datasets",
                  }, held_inputs_mounted=False, competition_submission=False,
                  interpretation="Author describes public GNPS NPLIB1. Raw markers are checked separately from that statement.")
    pin = emit(SOURCE_SEAL, report)
    print(json.dumps(dict(report, sha256=pin)), flush=True)


def public_origin():
    import math
    import re
    import shutil
    import tarfile
    from hashlib import sha256
    from zipfile import ZipFile

    import h5py
    import numpy as np

    public_url = "https://bio.informatik.uni-jena.de/wp-content/uploads/2020/08/svm_training_data.zip"
    source_url = "https://zenodo.org/api/records/23303289/files/"

    def peaks(raw):
        result, precursor, ms1 = [], None, False
        for line in raw.decode("utf-8", errors="replace").splitlines():
            words = line.strip().split()
            if len(words) < 2:
                if words and words[0].startswith(">"):
                    ms1 = words[0].lower() == ">ms1"
                continue
            if words[0].startswith((">", "#")):
                head = words[0].lower()
                if head in {">parentmass", ">pepmass", "#parentmass"}:
                    try:
                        precursor = round(float(words[1]), 8)
                    except ValueError:
                        pass
                if head.startswith(">"):
                    ms1 = head == ">ms1"
                continue
            if not ms1:
                try:
                    mass, intensity = map(float, words[:2])
                except ValueError:
                    continue
                if math.isfinite(mass) and math.isfinite(intensity) and mass > 0 and intensity > 0:
                    result.append((format(mass, ".11g"), format(intensity, ".11g")))
        if precursor is None or len({row[0] for row in result}) < 5:
            return None
        return sha256(repr((precursor, sorted(result))).encode()).hexdigest()

    with TemporaryDirectory(prefix="canopus-origin-") as temporary:
        p = Path(temporary)
        orig = public_download(public_url, p / "original.zip")
        public_sha, public_size = digest(orig), orig.stat().st_size
        original_raw, original_peak, public_names = set(), defaultdict(set), defaultdict(set)
        original_files = 0
        with ZipFile(orig) as archive:
            for item in archive.infolist():
                if item.is_dir() or not item.filename.lower().endswith(".ms"):
                    continue
                original_files += 1
                basename = Path(item.filename).stem
                text = archive.read(item)
                original_raw.add(sha256(text).hexdigest())
                signature = peaks(text)
                if signature:
                    original_peak[signature].add(basename)
                    public_names[basename].add(signature)
        if not original_files:
            raise ValueError("Original public archive does not contain .ms records")
        try:
            processed = public_download(source_url + "canopus_all.tar.gz", p / "canopus_all.tar.gz", AUTHOR_SOURCE_SHA)
            expected_rows = public_download(source_url + "canopus_compact.tar.gz", p / "canopus_compact.tar.gz", COMPACT_SHA)
        except RuntimeError as error:
            partial = dict(status="VERIFIED_PUBLIC_ORIGINAL_ONLY", public_original_sha256=public_sha,
                           public_original_bytes=public_size, public_ms_files=original_files,
                           public_supported_peak_signatures=len(original_peak),
                           public_original_url=public_url, error=str(error),
                           held_inputs_mounted=False, competition_submission=False)
            emit(ORIGIN_SEAL, partial)
            print(json.dumps(partial), flush=True)
            return
        entries = {}
        with tarfile.open(expected_rows, "r:gz") as archive:
            members = {m.name.removeprefix("./"): m for m in archive.getmembers() if m.isfile()}
            for fold in ("train", "val"):
                folder = f"data/compact/canopus/{fold}/"
                manifest = json.load(archive.extractfile(members[folder + "manifest.json"]))
                names = []
                for part in manifest["parts"]:
                    file = members[folder + part["path"] + "/names.npy"]
                    names.extend(np.load(io.BytesIO(archive.extractfile(file).read()), allow_pickle=False).tolist())
                if len(names) != FOLD_ROWS[fold]:
                    raise ValueError("Unexpected real training manifest")
                for name in names:
                    original, mark, _ = name.rpartition("_collision ")
                    if not mark or original in entries:
                        raise ValueError("Unexpected training identifier")
                    entries[original] = fold
        hdf_path = p / "spec_files.hdf5"
        with tarfile.open(processed, "r:gz") as archive:
            hdf, = [m for m in archive.getmembers() if Path(m.name).name == hdf_path.name and m.isfile()]
            with archive.extractfile(hdf) as source, hdf_path.open("wb") as output:
                shutil.copyfileobj(source, output)
        counts = defaultdict(Counter)
        prefixes = Counter()
        uncovered_alias_examples = []
        with h5py.File(hdf_path) as archive:
            for key, fold in sorted(entries.items()):
                raw = archive[key + ".ms"][()]
                raw = raw if isinstance(raw, bytes) else str(raw).encode()
                kind = "gnps_named" if re.search(r"GNPS|CCMSLIB", key, re.I) else "other_named"
                signature = peaks(raw)
                if sha256(raw).hexdigest() in original_raw:
                    match = "byte_identical"
                elif signature and signature in public_names[key]:
                    match = "same_name_exact_precursor_and_peaks"
                elif signature and signature in original_peak:
                    match = "alias_exact_precursor_and_peaks"
                else:
                    match = "unresolved"
                    if kind == "other_named" and len(uncovered_alias_examples) < 20:
                        uncovered_alias_examples.append(key)
                counts[fold][match] += 1
                counts[kind][match] += 1
                if kind == "other_named":
                    root = re.sub(r"\d+", "#", key).split("_")[:3]
                    prefixes["_".join(root)] += 1
    result = dict(status="audited_exact_public_origin", public_original_url=public_url, public_original_sha256=public_sha,
                  public_original_bytes=public_size, public_ms_files=original_files, exact_training_archive_sha256=AUTHOR_SOURCE_SHA,
                  fit_and_validation_source_rows=len(entries), match_counts=counts,
                  most_common_other_name_patterns=prefixes.most_common(25),
                  unresolved_other_example_ids=uncovered_alias_examples,
                  policy="Exact training compact membership. Match original public GNPS/MassBank export by full raw bytes or precursor with entire peak multiset. Names alone do not qualify.",
                  data_origin_statement="https://bio.informatik.uni-jena.de/data/",
                  author_original_source_link="https://raw.githubusercontent.com/samgoldman97/mist/main_v2/data_processing/canopus_train/00_download_canopus_data.sh",
                  held_inputs_mounted=False, competition_submission=False)
    emit(ORIGIN_SEAL, result)
    print(json.dumps(result), flush=True)


def compact_link():
    prepare_rdkit()
    import re
    import tarfile
    from zipfile import ZipFile

    import numpy as np

    official = "https://bio.informatik.uni-jena.de/wp/wp-content/uploads/2020/08/svm_training_data.zip"
    original_sha = "17d5cfb1165fd6649f2d25f6d71b1a1ef446b5544269e35fc61075c29642a225"
    code_sha = "ef9c7c46d3a782d53dc66809867c28c55ffbd7dbcc46b82e9ecf5c7c117e24b4"
    scopes = defaultdict(Counter)
    other_prefix = Counter()
    with TemporaryDirectory(prefix="canopus-compact-link-") as raw:
        out = Path(raw)
        original = public_download(official, out / "svm_training_data.zip", original_sha)
        compact = public_download("https://zenodo.org/api/records/23303289/files/canopus_compact.tar.gz/content",
                                  out / "canopus_compact.tar.gz", COMPACT_SHA)
        framework = public_download(f"https://codeload.github.com/coleygroup/MIST/zip/{AUTHOR_REV}",
                                    out / "mist_author_source.zip", code_sha)
        with ZipFile(framework) as z:
            prefix = f"MIST-{AUTHOR_REV}/src/"
            if z.comment.decode() != AUTHOR_REV:
                raise ValueError("Published MIST revision mismatch")
            z.extractall(out, [name for name in z.namelist() if name.startswith(prefix)])
        sys.path.insert(0, str(out / prefix))
        from mist.data.featurizers import merge_ms_spectrum
        from mist.utils.chem_utils import VALID_MONO_MASSES, get_ion_idx, ion_to_mass

        h_idx = get_ion_idx("[M+H]+")
        proton = ion_to_mass["[M+H]+"]
        with ZipFile(original) as spectra, tarfile.open(compact, "r:gz") as archive:
            by_name = defaultdict(list)
            for item in spectra.infolist():
                if not item.is_dir() and item.filename.lower().endswith(".ms"):
                    by_name[Path(item.filename).stem].append(item)
            files = {m.name.removeprefix("./"): m for m in archive.getmembers() if m.isfile()}
            for fold in ("train", "val"):
                base = f"data/compact/canopus/{fold}/"
                manifest = json.load(archive.extractfile(files[base + "manifest.json"]))
                count = 0
                for part in manifest["parts"]:
                    root = base + part["path"] + "/"
                    values = {}
                    for field in ("names", "form_vec", "ion_vec", "intens", "peak_type", "lengths"):
                        node = files[root + field + ".npy"]
                        values[field] = np.load(io.BytesIO(archive.extractfile(node).read()), allow_pickle=False)
                    for index, name in enumerate(values["names"].tolist()):
                        mid, marker, _ = name.rpartition("_collision ")
                        if not marker:
                            raise ValueError("Expected IDs in exact published compact recipe")
                        count += 1
                        by_prefix = "gnps_named" if re.search(r"GNPS|CCMSLIB", mid, re.I) else "other_named"
                        if by_prefix == "other_named":
                            other_prefix["_".join(re.sub(r"\d+", "#", mid).split("_")[:3])] += 1
                        unique = by_name.get(mid, [])
                        if not unique:
                            match = "not_in_public_names"
                        else:
                            length = int(values["lengths"][index])
                            positions = np.flatnonzero(values["peak_type"][index, :length] == 0)
                            if not len(positions):
                                match = "name_found_but_cls_only"
                            elif not (values["ion_vec"][index, positions] == h_idx).all():
                                match = "name_found_other_ion"
                            else:
                                mz = values["form_vec"][index, positions] @ VALID_MONO_MASSES + proton
                                intensity = values["intens"][index, positions].astype(np.float64)
                                match = "name_found_feature_mismatch"
                                for member in unique:
                                    merged = merge_ms_spectrum(spectra.read(member).decode(errors="replace"))
                                    if not len(merged):
                                        continue
                                    delta = np.abs(mz[:, None] - merged[None, :, 0])
                                    masked = delta <= np.maximum(200., mz[:, None]) * 20e-6
                                    amplitude = np.abs(intensity[:, None] - merged[None, :, 1]) <= 5e-4
                                    if (masked & amplitude).any(axis=1).all():
                                        match = "name_and_all_fragment_features_reproduced"
                                        break
                        scopes[fold][match] += 1
                        scopes[by_prefix][match] += 1
                if count != FOLD_ROWS[fold]:
                    raise ValueError("The original compact training row count changed")
    report = dict(status="audited_compact_feature_origin", public_original_sha256=original_sha,
                  compact_sha256=COMPACT_SHA, public_origin=official, source_rows=FOLD_ROWS["train"]+FOLD_ROWS["val"],
                  counts=scopes, other_name_patterns=other_prefix.most_common(20), held_inputs_mounted=False,
                  competition_submission=False,
                  scope="Exact public source IDs and all precomputed non-CLS feature masses and intensities bound to the original GNPS/MassBank export. Matching peaks use the author 20 ppm limit and float16 quantization.")
    emit(COMPACT_LINK_SEAL, report)
    print(json.dumps(report), flush=True)


def overlap():
    prepare_rdkit()
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    public = json.loads(checked(ASSET, "mist_noaug_assets_seal.json", ASSET_SHA).read_bytes())
    if (public["model_sha256"] != CANOPUS_MODEL_SHA or public["source_rows"] != FOLD_ROWS
            or public["public_folds_sha256"] != FOLDS_SHA):
        raise ValueError("Expected prior per-row rebound author folds and real-only checkpoint")
    folds = json.loads(checked(ASSET, "public_canopus_folds.json", FOLDS_SHA).read_bytes())
    tautomer = rdMolStandardize.TautomerEnumerator()

    def descriptor(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Published or held structure is not parseable")
        Chem.RemoveStereochemistry(mol)
        canon = tautomer.Canonicalize(mol)
        keys = [Chem.MolToInchiKey(m)[:14] for m in (mol, canon)]
        cores = set()
        for structure in (mol, canon):
            core = MurckoScaffold.GetScaffoldForMol(structure)
            if core.GetNumAtoms():
                cores.add(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core), isomericSmiles=False))
        return keys, cores

    training_keys, training_cores = set(), set()
    for smiles, raw_key in {tuple(row) for fold in ("train", "val") for row in folds[fold]}:
        keys, cores = descriptor(smiles)
        training_keys.update([raw_key, *keys])
        training_cores.update(cores)
    roster = json.loads(checked(FROZEN, "diffms_mb110_roster.json", FROZEN_SHA).read_bytes())
    records = pq.read_table(checked(LABELS, "labels.parquet", LABEL_SHA),
                           columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    eligible, rejected = [], Counter()
    for row in records:
        mid = row["molecule_id"]
        if mid not in roster:
            continue
        keys, cores = descriptor(row["truth_smiles"])
        if row["candidate_id"] != keys[-1]:
            raise ValueError("Label normalization mismatch")
        if training_keys.intersection(keys):
            rejected["identity_overlap"] += 1
        elif training_cores.intersection(cores):
            rejected["scaffold_overlap"] += 1
        elif not cores:
            rejected["no_generic_scaffold"] += 1
        else:
            eligible.append(mid)
    if len(eligible) + rejected.total() != len(roster):
        raise ValueError("Incomplete frozen exposure audit")
    report = dict(status="sealed", labels_exported=False, eligible=len(eligible), frozen=len(roster),
                  roster_sha256=FROZEN_SHA, eligible_sha256=emit(ELIGIBLE, sorted(eligible)),
                  model_sha256=CANOPUS_MODEL_SHA, fold_sha256=FOLDS_SHA, rejected=rejected,
                  train_val_identity_keys=len(training_keys), train_val_generic_scaffolds=len(training_cores))
    emit(OVERLAP_SEAL, report)
    print(json.dumps(report), flush=True)


def posterior():
    prepare_rdkit()
    import h5py
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from zipfile import ZipFile

    torch.set_num_threads(4)
    source = json.loads(checked(SOURCE, SOURCE_SEAL, SOURCE_PIN).read_bytes())
    if (source["archive_sha256"] != AUTHOR_SOURCE_SHA or source["compact_sha256"] != COMPACT_SHA
            or source["held_inputs_mounted"] or source["model_sha256"] != CANOPUS_MODEL_SHA
            or source["accession_metadata"].get("nist_metadata", 0)):
        raise ValueError("No eligible verified public-real training source")
    if any(INPUT.rglob("labels.parquet")):
        raise ValueError("Posterior inference may only see anonymous query spectra")
    asset = checked(ASSET, "mist_noaug_assets_seal.json", ASSET_SHA)
    manifest = json.loads(asset.read_bytes())
    qualification = json.loads(checked(OVERLAP, OVERLAP_SEAL, OVERLAP_PIN).read_bytes())
    selected = json.loads(checked(OVERLAP, ELIGIBLE, qualification["eligible_sha256"]).read_bytes())
    if qualification["labels_exported"] or len(selected) != qualification["eligible"] or not selected:
        raise ValueError("Expected detached eligible keys")
    roster = json.loads(checked(FROZEN, "diffms_mb110_roster.json", FROZEN_SHA).read_bytes())
    measured = pq.read_table(checked(QUERY, "test.parquet", QUERY_SHA),
                             columns=["molecule_id", "spectrum_id", "precursor_mz", "adduct",
                                      "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]).to_pylist()
    groups = defaultdict(list)
    for scan in measured:
        if scan["molecule_id"] in selected and scan["adduct"] == "[M+H]+":
            groups[scan["molecule_id"]].append(scan)
    if groups.keys() != set(selected):
        raise ValueError("Frozen scans and qualifying anonymous queries differ")
    references = {mid: next(row for row in groups[mid] if row["spectrum_id"] == roster[mid]["spectrum_id"])
                  for mid in selected}
    arrays, counts = {arm: [] for arm in VIEWS}, {arm: [] for arm in VIEWS}
    with TemporaryDirectory(prefix="canopus-mb110-") as raw:
        tmp = Path(raw)
        code = asset.with_name("mist_author_source.zip")
        if digest(code) != manifest["code_sha256"]:
            raise ValueError("Published model source ZIP changed")
        with ZipFile(code) as archive:
            root = f"MIST-{AUTHOR_REV}/src"
            if archive.comment.decode() != AUTHOR_REV:
                raise ValueError("Unexpected original source revision")
            archive.extractall(tmp, (name for name in archive.namelist() if name.startswith(root + "/")))
        sys.path.insert(0, str(tmp / root))
        from mist.data.data import Spectra
        from mist.data.featurizers import PeakFormula
        from mist.data.input_signal import collate_spectrum_only
        from mist.models.scaled_mist import ScaledMIST

        weight = torch.load(checked(ASSET, "mist_canopus_noaug.ckpt", CANOPUS_MODEL_SHA),
                            map_location="cpu", weights_only=True, mmap=True)
        if (weight["checkpoint_kind"] != "mist_ema_release" or weight["config"]["data"]["dataset_name"] != "canopus_all"
                or weight["config"]["experiment"]["synthetic_training"] is not False):
            raise ValueError("Checkpoint must declare only real CANOPUS training")
        model = ScaledMIST(**weight["config"]["model"])
        model.load_state_dict(weight["ema_model"], strict=True)
        model = model.eval()
        eligible_wrong = {}
        with h5py.File(tmp / "spec_files.hdf5", "w") as store:
            for mid in selected:
                reference = references[mid]
                precursor = float(reference["precursor_mz"])
                instrument = reference["instrument_type"]
                options = [(abs(precursor - float(other["precursor_mz"])), name) for name, other in references.items()
                           if mid != name and instrument == other["instrument_type"]
                           and reference["ms2_mzs"] != other["ms2_mzs"]
                           and abs(precursor - float(other["precursor_mz"])) <= precursor * 1e-5]
                donor = min(options)[1] if options else None
                eligible_wrong[mid] = donor
                for arm in VIEWS[:-1]:
                    if arm == "matched_wrong" and donor is None:
                        continue
                    treatment = groups[donor] if arm == "matched_wrong" else groups[mid]
                    shift = roster[mid]["fragment_shift_da"] if arm == "shifted" else 0.
                    lines = [f">parentmass {precursor:.12f}"]
                    for i, spectrum in enumerate(treatment):
                        lines.append(f">collision {i}")
                        lines.extend(f"{mz+shift:.12f} {intensity:.12g}"
                                     for mz, intensity in zip(spectrum["ms2_mzs"], spectrum["ms2_normalized_intensities"], strict=True)
                                     if mz + shift > 0 and intensity > 0)
                    store.create_dataset(f"{mid}_{arm}.ms", data="\n".join(lines)+"\n",
                                         dtype=h5py.string_dtype("utf-8"))
        featurizer = PeakFormula(dataset_root=tmp, max_peaks=10, subformula_ppm=20, merge_collision_energies=True)
        with torch.inference_mode():
            for mid in selected:
                samples = {}
                for arm in VIEWS[:-1]:
                    if arm == "matched_wrong" and eligible_wrong[mid] is None:
                        continue
                    molecule = Spectra(spectra_name=f"{mid}_{arm}", spectra_formula=roster[mid]["formula"],
                                       instrument="Q-ToF (LCMS)", ionization="[M+H]+")
                    features = featurizer.featurize(molecule, train_mode=False)
                    length = len(features["peak_type"])
                    if not 1 <= length <= 11:
                        raise ValueError("Expected native assigned fragment plus one CLS convention")
                    pad = (0, 11-length)
                    samples[arm] = dict(form_vec=np.pad(features["form_vec"], (pad, (0, 0))),
                                        ion_vec=np.pad(features["ion_vec"], pad),
                                        intens=np.pad(features["frag_intens"].astype(np.float16), pad),
                                        peak_type=np.pad(features["peak_type"], pad), lengths=length,
                                        instruments=features["instrument"], row_index=len(samples))
                real = samples["measured"]
                cls, = np.flatnonzero(real["peak_type"] == 3)
                # Preserve the exact measured precursor token and remove its fragment tokens.
                cls_only = dict(lengths=1, instruments=real["instruments"], row_index=len(samples))
                for name in ("form_vec", "ion_vec", "intens", "peak_type"):
                    values = cls_only[name] = np.zeros_like(real[name])
                    values[0] = real[name][cls]
                samples["cls_only"] = cls_only
                batch = collate_spectrum_only(list(samples.values()))
                batch.pop("row_indices")
                raw, _ = model(batch)
                fp = raw.float().numpy()
                if fp.shape != (len(samples),4096) or not np.isfinite(fp).all() or (fp < 0).any() or (fp > 1).any():
                    raise ValueError("Expected finite probabilities in all named conditions")
                by_arm = dict(zip(samples, fp, strict=True))
                for arm in VIEWS:
                    arrays[arm].append(by_arm.get(arm, np.full(4096,np.nan,dtype=np.float32)))
                    counts[arm].append(samples[arm]["lengths"] - 1 if arm in samples else -1)
    arrays = {arm: np.stack(values) for arm, values in arrays.items()}
    probes = {}
    for arm in VIEWS[1:]:
        keep = np.flatnonzero(np.asarray(counts[arm]) >= 0)
        real = arrays["measured"][keep]
        control = arrays[arm][keep]
        diffs = np.abs(real - control).max(axis=1)
        bits = [set(a) == set(b) for a,b in zip(np.argsort(-real,axis=1)[:,:32], np.argsort(-control,axis=1)[:,:32],strict=True)]
        probes[arm] = dict(pairs=len(diffs), max_abs=float(max(diffs, default=0.)),
                           pairs_above_roundoff=int((diffs > 1e-5).sum()), changed_top32=len(bits)-sum(bits))
    output = OUTPUT / POSTERIOR_FILE
    np.savez_compressed(output,mids=np.asarray(selected),formulas=np.asarray([roster[mid]["formula"] for mid in selected]),
                        **arrays, **{f"{arm}_fragments":np.asarray(rows) for arm,rows in counts.items()})
    report = dict(status="sealed", labels_mounted=False, cases=len(selected), fingerprint_bits=4096,
                  mist_sha256=CANOPUS_MODEL_SHA, eligible_sha256=qualification["eligible_sha256"],
                  posteriors_sha256=digest(output), source_audit_sha256=SOURCE_PIN, overlap_sha256=OVERLAP_PIN,
                  checkpoint_step=int(weight["step"]), source_sha256=digest(Path(__file__)),
                  available_cases={arm:sum(n>=0 for n in counts[arm]) for arm in VIEWS},
                  assigned_fragments={arm:sum(max(n,0) for n in counts[arm]) for arm in VIEWS}, spectral_probes=probes)
    emit(POSTERIOR_SEAL, report)
    print(json.dumps(report),flush=True)


def build(stage, out, source_pin, overlap_pin):
    from inspect import getsource
    import re

    refs = {"source":SOURCE, "origin":ORIGIN, "compact-link":COMPACT_LINK, "overlap":OVERLAP, "posterior":POSTERIOR}
    kernels = {"source":[], "origin":[], "compact-link":[], "overlap":[ASSET,FROZEN,LABELS],
               "posterior":[SOURCE,OVERLAP,ASSET,FROZEN,QUERY]}
    if stage == "posterior" and any(not re.fullmatch(r"[0-9a-f]{64}", p or "") for p in [source_pin,overlap_pin]):
        raise ValueError("Expected exact externally verified public source and overlap digests")
    shared, _, _ = Path(__file__).read_text().partition("\ndef source_audit():")
    runtime = {"source":source_audit,"origin":public_origin,"compact-link":compact_link,"overlap":overlap,
               "posterior":posterior}[stage]
    program = "\n\n".join((shared, f"SOURCE_PIN={source_pin!r}\nOVERLAP_PIN={overlap_pin!r}",
                            getsource(runtime), runtime.__name__+"()"))+"\n"
    compile(program, refs[stage], "exec")
    out.mkdir(parents=True,exist_ok=True)
    (out/"run.py").write_text(program)
    ref=refs[stage].rsplit("/",1)[0]
    public_only = stage in ("source", "origin", "compact-link")
    meta=dict(id=ref,title=ref.split("/")[1],code_file="run.py",language="python",kernel_type="script",
              is_private=True,enable_gpu=False,enable_internet=public_only,
              dataset_sources=[] if stage in ("source", "origin") else [METRIC], kernel_sources=kernels[stage],
              competition_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("source","origin","compact-link","overlap","posterior"))
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--source-pin")
    cli.add_argument("--overlap-pin")
    build(**vars(cli.parse_args()))
