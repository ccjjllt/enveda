"""Compare the public real-only ScaledMIST to the archived WHUF ranker."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from catalog_prior_whuf import OWNER, PINS, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-catalog-mist-noaug"
ASSETS = SLUG + "-assets"
REVISION = "48e339be6535546c87ba4f6b81a0f787c2e4ac40"
MODEL = "mist_canopus_noaug.ckpt"
MODEL_SHA = "ff1f6897ca3b77eeed5ee17efc46ede61f80db0579bf028fffb85b86cb07752c"
COMPACT = "canopus_compact.tar.gz"
COMPACT_SHA = "a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8"
SOURCE = "canopus_all.tar.gz"
SOURCE_SHA = "32bbe0206c80583feadea4f3b02db2115c74dc62fa030a8deba516b03d27d484"
POOL = "enveda-075-whuf-catalog-structure-pool"
POOL_SHA = "7d1580cc4e5f6d46ba02c032902079934c6650020810fc6ccb9d58051882b6c0"
BASE = "enveda-075-whuf-catalog-mist-rank"
BASE_SHA = "2480286614f1e890430d1304b052c012189ef2b88f2a6fa90f2e703a5ae19f66"
NEW_ARMS = ("noaug", "shifted_noaug", "noaug_at_0187", "shifted_noaug_at_0187")
OLD_ARMS = {"catalog": "catalog", "mass": "mass", "legacy_mist": "mist", "legacy_shifted": "shifted_mist"}


def fetch(url, path, expected=None):
    import time
    import requests

    for attempt in range(4):
        try:
            with requests.get(url, timeout=(30, 90), stream=True) as response:
                response.raise_for_status()
                with path.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            fingerprint = digest(path)
            if expected is not None and fingerprint != expected:
                raise ValueError(f"Unexpected bytes from {url}")
            return fingerprint
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def stage(tmp, out):
    import csv
    import io
    import tarfile
    from zipfile import ZipFile

    import numpy as np

    repository = f"https://codeload.github.com/coleygroup/MIST/zip/{REVISION}"
    zenodo = "https://zenodo.org/records/23303289/files/"
    code = out / "mist_author_source.zip"
    code_hash = fetch(repository, code)
    with ZipFile(code) as archive:
        if archive.comment.decode() != REVISION:
            raise ValueError("Unexpected Git revision in the source ZIP")
    for name, pin in ((COMPACT, COMPACT_SHA), (SOURCE, SOURCE_SHA)):
        fetch(zenodo + name, tmp / name, pin)

    released = {}
    compact_manifests = {}
    with tarfile.open(tmp / COMPACT, "r:gz") as archive:
        members = {n.name.removeprefix("./"): n for n in archive.getmembers() if n.isfile()}
        for fold in ("train", "val", "test"):
            prefix = f"data/compact/canopus/{fold}/"
            filenames = [name for name in members if name.startswith(prefix)]
            manifest = json.load(archive.extractfile(members[prefix + "manifest.json"]))
            print(f"Released compact {fold} manifest: {json.dumps(manifest, sort_keys=True)}", flush=True)
            count = int(manifest["rows"])
            corpus = str(manifest.get("dataset_name", manifest.get("dataset", ""))).lower()
            if not 0 < count <= 15_000 or corpus not in {"canopus_all", "canopus", "canopus_train"} or manifest.get("split") != fold:
                raise ValueError(f"Unexpected compact feature fold {fold}")
            fp_description = str(manifest.get("fingerprint", ""))
            if fp_description and ("morgan" not in fp_description.lower() or "4096" not in fp_description):
                raise ValueError("Incompatible candidate fingerprint")
            compact_manifests[fold] = {"dataset_name": corpus, "rows": count, "kind": manifest.get("kind"),
                                       "fingerprint": fp_description, "max_peaks": manifest.get("max_peaks")}
            parts = []
            for part in manifest["parts"]:
                prefix_part = prefix + part["path"] + "/"
                names = np.load(io.BytesIO(archive.extractfile(members[prefix_part + "names.npy"]).read()), allow_pickle=False)
                ids = np.load(io.BytesIO(archive.extractfile(members[prefix_part + "structure_ids.npy"]).read()), allow_pickle=False)
                if part.get("source") or part.get("index") or names.shape != (part["rows"],) or names.shape != ids.shape:
                    raise ValueError("Expected a row-materialized compact part")
                parts.extend(zip(names.tolist(), ids.tolist(), strict=True))
            if len(parts) != count or len({name for name, _ in parts}) != count:
                raise ValueError(f"Unexpected compact identities in {fold}")
            released[fold] = dict(parts)
            if fold == "val":
                for name in filenames:
                    path = out / "canopus_validation" / Path(name.removeprefix(prefix))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.extractfile(members[name]).read())

    with tarfile.open(tmp / SOURCE, "r:gz") as archive:
        members = {n.name.removeprefix("./"): n for n in archive.getmembers() if n.isfile()}
        labels_raw = archive.extractfile(members["data/canopus_all/labels.tsv"]).read()
        split_raw = archive.extractfile(members["data/canopus_all/splits/source_splits/canopus_hplus_100_0.tsv"]).read()
    labels = {r["spec"]: (r["smiles"], r["inchikey"].split("-")[0])
              for r in csv.DictReader(io.StringIO(labels_raw.decode()), delimiter="\t")}
    split = {r["name"]: r["split"] for r in csv.DictReader(io.StringIO(split_raw.decode()), delimiter="\t")}
    exposure = {}
    fold_audit = {}
    for fold, records in released.items():
        rebound = []
        missing = wrong_fold = wrong_key = 0
        for name, key in records.items():
            spec, delimiter, energy = name.rpartition("_collision ")
            if not delimiter or not spec or not energy or spec not in labels:
                missing += 1
                continue
            if split.get(spec) != fold:
                wrong_fold += 1
            if labels[spec][1] != key:
                wrong_key += 1
            rebound.append(labels[spec])
        fold_audit[fold] = dict(rows=len(records), absent_source_spectrum=missing, wrong_fold=wrong_fold, wrong_connectivity=wrong_key)
        exposure[fold] = sorted(set(rebound))
    print(json.dumps(fold_audit, sort_keys=True), flush=True)
    if any(a["absent_source_spectrum"] or a["wrong_fold"] or a["wrong_connectivity"] for a in fold_audit.values()):
        raise ValueError("Published CE-tagged compact rows differ from the original source split or structure labels")
    fetch(zenodo + MODEL, out / MODEL, MODEL_SHA)
    sources = {"model_sha256": MODEL_SHA, "canopus_source_sha256": SOURCE_SHA, "compact_sha256": COMPACT_SHA,
               "labels_sha256": sha256(labels_raw).hexdigest(), "split_sha256": sha256(split_raw).hexdigest(),
               "public_folds_sha256": emit(out / "public_canopus_folds.json", exposure),
               "code_sha256": code_hash, "code_revision": REVISION, "license": "MIT",
               "source_rows": {k: len(v) for k, v in released.items()},
               "compact_manifests": compact_manifests,
               "compact_source_binding": fold_audit,
               "description_row_counts": {"train": 9181, "val": 401, "test": 819},
               "validation_files": {str(p.relative_to(out)): digest(p) for p in sorted((out / "canopus_validation").rglob("*")) if p.is_file()}}
    emit(out / "mist_noaug_assets_seal.json", dict(status="sealed", **sources))
    print(json.dumps({k: v for k, v in sources.items() if k != "validation_files"}), flush=True)


def load_assets(tmp, asset_pin):
    import sys
    from zipfile import ZipFile

    seal_path = mounted(ASSETS, "mist_noaug_assets_seal.json")
    seal = checked(seal_path, asset_pin)
    root = seal_path.parent
    archive_path = root / "mist_author_source.zip"
    if seal["status"] != "sealed" or seal["code_revision"] != REVISION or digest(archive_path) != seal["code_sha256"]:
        raise ValueError("The published MIST code changed")
    if any(digest(root / name) != pin for name, pin in seal["validation_files"].items()):
        raise ValueError("The published checkpoint calibration set changed")
    with ZipFile(archive_path) as archive:
        if archive.comment.decode() != REVISION:
            raise ValueError("MIST code revision changed")
        source_root = f"MIST-{REVISION}/src/"
        archive.extractall(tmp / "author", [n for n in archive.namelist() if n.startswith(source_root)])
    sys.path.insert(0, str(tmp / "author" / source_root))

    import torch
    from mist.models.scaled_mist import ScaledMIST, count_parameters

    file = root / MODEL
    if seal["model_sha256"] != MODEL_SHA or digest(file) != MODEL_SHA:
        raise ValueError("The model differs from the official real-only release")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    data = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    if (data["checkpoint_kind"] != "mist_ema_release" or data["config"]["data"]["dataset_name"] != "canopus_all"
            or data["config"]["experiment"]["synthetic_training"] is not False):
        raise ValueError("The published checkpoint does not declare real-only NPLIB1 training")
    model = ScaledMIST(**data["config"]["model"])
    model.load_state_dict(data["ema_model"], strict=True)
    if model.output_size != 4096 or count_parameters(model) != 72296996:
        raise ValueError("Published model dimensions differ")
    return root, model.eval(), {"step": int(data["step"]),
                                "embed_instrument": data["config"]["model"].get("embed_instrument", False),
                                "model_parameters": count_parameters(model)}


def author_threshold(model, val_dir, expected_rows):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from mist.data.compact import CompactFeatureDataset, collate_compact
    from mist.metrics import calibrate_threshold

    dataset = CompactFeatureDataset(val_dir)
    if dataset.manifest["split"] != "val" or len(dataset) != expected_rows:
        raise ValueError("The validation threshold requires the published real validation split")
    predictions, targets = [], []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=32, collate_fn=collate_compact):
            observed, _ = model(batch)
            predictions.append(observed.float().numpy())
            targets.append(batch["targets"].numpy())
    probability = np.concatenate(predictions)
    if not np.isfinite(probability).all():
        raise ValueError("Nonfinite validation predictions")
    return calibrate_threshold(probability, np.concatenate(targets))


def prepare_ms(rows, hdf):
    import h5py
    import numpy as np

    names = []
    with h5py.File(hdf, "w") as store:
        for row in rows:
            q, mz = row["query"], float(row["precursor_mz"])
            peaks = np.asarray(row["peaks"], dtype=np.float64)
            if row["adduct"] != "[M+H]+" or not np.isfinite(mz) or not np.isfinite(peaks).all() or peaks.shape[1] != 2:
                raise ValueError("Invalid frozen anonymous WHUF spectrum")
            pair = []
            for arm, shift in (("actual", 0), ("shifted", .035)):
                name = f"{q}_{arm}"
                lines = [f">parentmass {mz:.12f}", ">ms2"]
                lines.extend(f"{m+shift:.12f} {i:.12g}" for m, i in peaks)
                store.create_dataset(name+".ms", data="\n".join(lines)+"\n", dtype=h5py.string_dtype("utf-8"))
                pair.append(name)
            names.append(tuple(pair))
    return names


def probabilities(model, featurizer, spectra):
    import numpy as np
    import torch
    from mist.data.input_signal import collate_spectrum_only

    signals = []
    for index, spectrum in enumerate(spectra):
        features = featurizer.featurize(spectrum, train_mode=False)
        n = len(features["peak_type"])
        if not 1 <= n <= 11:
            raise ValueError("The author feature width changed")
        pad = (0, 11-n)
        signals.append(dict(form_vec=np.pad(features["form_vec"], (pad, (0, 0))),
                            ion_vec=np.pad(features["ion_vec"], pad), intens=np.pad(features["frag_intens"].astype(np.float16), pad),
                            peak_type=np.pad(features["peak_type"], pad), lengths=n,
                            instruments=features["instrument"], row_index=index))
    batch = collate_spectrum_only(signals)
    batch.pop("row_indices")
    with torch.inference_mode():
        probs, _ = model(batch)
        probs = probs.float().numpy()
    if probs.shape != (len(signals), 4096) or not np.isfinite(probs).all():
        raise ValueError("Invalid author-model predictions")
    return probs, [x["lengths"]-1 for x in signals]


def candidate_rank(probs, records, threshold):
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    generator = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    variants = []
    owners = []
    for i, record in enumerate(records):
        for variant in record["variants"]:
            mol = Chem.MolFromSmiles(variant["smiles"])
            if mol is None:
                raise ValueError("Frozen structure could not be parsed")
            variants.append(generator.GetFingerprint(mol))
            owners.append(i)
    ranks = {}
    for name, p, cut in zip(NEW_ARMS, (*probs, *probs), (threshold, threshold, .187, .187), strict=True):
        bits = DataStructs.ExplicitBitVect(4096)
        bits.SetBitsFromList(np.flatnonzero(p >= cut).tolist())
        scores = np.zeros(len(records), dtype=np.float64)
        if variants:
            np.maximum.at(scores, owners, DataStructs.BulkTanimotoSimilarity(bits, variants))
        ranks[name] = sorted(range(len(records)), key=lambda i: (-scores[i], i))
    return ranks


def predict(tmp, out, asset_pin):
    import lzma
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the official RDKit fingerprint runtime")
    root, model, model_config = load_assets(tmp, asset_pin)
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula

    source_seal = checked(root / "mist_noaug_assets_seal.json", asset_pin)
    threshold, calibration = author_threshold(model, root / "canopus_validation", source_seal["source_rows"]["val"])
    original = lzma.decompress((tmp / "whuf_spectra.xz").read_bytes())
    if sha256(original).hexdigest() != PINS["whuf_spectra.json"]:
        raise ValueError("WHUF blind spectra changed")
    raw = json.loads(original)
    pool_path = mounted(POOL, "whuf_catalog_structure_seal.json")
    pool_seal = checked(pool_path, POOL_SHA)
    pool = checked(pool_path.with_name("whuf_catalog_structure_candidates.json"), pool_seal["structure_candidates_sha256"])
    if len(raw) != 42 or {r["query"] for r in raw} != pool["queries"].keys():
        raise ValueError("Frozen pool and acquisitions differ")
    names = prepare_ms(raw, tmp / "spec_files.hdf5")
    featurizer = PeakFormula(dataset_root=tmp, max_peaks=10, subformula_ppm=20, merge_collision_energies=True)
    rankings = {}
    for i, (row, pair) in enumerate(zip(raw, names, strict=True)):
        q = row["query"]
        formula, = pool["queries"][q]["top1"]
        cases = [Spectra(spectra_name=name, spectra_formula=formula, instrument="Q-ToF (LCMS)", ionization="[M+H]+") for name in pair]
        probs, counts = probabilities(model, featurizer, cases)
        slates = pool["formula_structures"].get(formula, [])
        rankings[q] = dict(ranks=candidate_rank(probs, slates, threshold), assigned_tokens=counts, candidate_identities=len(slates))
        if (i + 1) % 10 == 0:
            print(f"Scored {i+1}/42 anonymous spectra", flush=True)
    estimate = emit(out / "whuf_mist_noaug_predictions.json", rankings)
    emit(out / "whuf_mist_noaug_prediction_seal.json", dict(status="sealed", predictions_sha256=estimate,
         pool_sha256=POOL_SHA, assets_sha256=asset_pin, spectra=len(rankings), model_sha256=MODEL_SHA, model_config=model_config,
         query_sha256=PINS["whuf_spectra.json"], native_calibration=calibration,
         policy="Use documented ScaledMIST native fixed 10 assigned fragments plus CLS, 20 ppm and canonical QTOF. Use author calibration from real validation data only; historical .187 is sensitivity. Same top1 COCONUT pool. Control adds 35 mDa to fragment locations only."))


def grade(tmp, out, asset_pin, pred_pin):
    import csv
    from rdkit import Chem, RDLogger
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    assets = mounted(ASSETS, "mist_noaug_assets_seal.json")
    asset = checked(assets, asset_pin)
    exposure = checked(assets.with_name("public_canopus_folds.json"), asset["public_folds_sha256"])
    official = {}
    raw = {}
    for fold, records in exposure.items():
        official[fold] = {identify(smiles) for smiles, _ in records}
        if None in official[fold]:
            raise ValueError(f"Could not certify every official identity in {fold}")
        raw[fold] = {key for _, key in records}
    label = checked(tmp / "whuf_labels.json", PINS["whuf_labels.json"])
    groups = checked(tmp / "identity_groups_private.json", PINS["identity_groups_private.json"])
    pilots = checked(tmp / "separate_scoring_labels.json", PINS["separate_scoring_labels.json"])
    dropped = {r["key"] for r in pilots.values()}
    p = mounted(SLUG, "whuf_mist_noaug_prediction_seal.json")
    receipt = checked(p, pred_pin)
    predictions = checked(p.with_name("whuf_mist_noaug_predictions.json"), receipt["predictions_sha256"])
    p = mounted(BASE, "whuf_catalog_mist_seal.json")
    old = checked(p, BASE_SHA)
    history = checked(p.with_name("whuf_catalog_mist_predictions.json"), old["prediction_sha256"])["ranks"]
    p = mounted(POOL, "whuf_catalog_structure_seal.json")
    source = checked(p, POOL_SHA)
    pool = checked(p.with_name("whuf_catalog_structure_candidates.json"), source["structure_candidates_sha256"])
    if (receipt["status"] != "sealed" or receipt["assets_sha256"] != asset_pin or receipt["pool_sha256"] != POOL_SHA
            or old["pool_sha256"] != POOL_SHA or predictions.keys() != history.keys() or predictions.keys() != label.keys()):
        raise ValueError("The independent evaluation does not refer to the same spectra and candidate pool")
    rows = []
    for group in groups:
        truth, = {identify(label[q]["smiles"]) for q in group}
        if truth is None:
            raise ValueError("Unbound curated WHUF identity")
        if truth[0] in dropped:
            continue
        q = min(group)
        formula, = pool["queries"][q]["top1"]
        slate = [(r["identity"][0], tuple(tuple(item) for item in r["identity"][1]))
                 for r in pool["formula_structures"].get(formula, [])]
        raw_keys = {Chem.MolToInchiKey(Chem.MolFromSmiles(label[q]["smiles"]))[:14] for q in group}
        seen_train = truth in official["train"] or bool(raw_keys & raw["train"])
        seen_val = truth in official["val"] or bool(raw_keys & raw["val"])
        seen_test = truth in official["test"] or bool(raw_keys & raw["test"])
        row = dict(molecule_id=q, canopus_train=seen_train, canopus_val=seen_val, canopus_test=seen_test,
                   train_or_val=seen_train or seen_val, truth_in_pool=truth in slate,
                   actual_assigned=predictions[q]["assigned_tokens"][0], shifted_assigned=predictions[q]["assigned_tokens"][1])
        orders = predictions[q]["ranks"] | {k: history[q][v] for k, v in OLD_ARMS.items()}
        for arm, order in orders.items():
            if sorted(order) != list(range(len(slate))):
                raise ValueError("A score arm altered the fixed candidate membership")
            row[arm] = next((i for i,j in enumerate(order,1) if slate[j] == truth), 0)
        rows.append(row)
    if len(rows) != 37 or sum(r["truth_in_pool"] for r in rows) != 35:
        raise ValueError("Incorrect WHUF scoring eligibility")

    def measures(data):
        if not data:
            return None
        return {a: dict(top1=sum(r[a] == 1 for r in data), top5=sum(0 < r[a] <= 5 for r in data),
                        top25=sum(0 < r[a] <= 25 for r in data), mrr25=sum(1/r[a] for r in data if 0 < r[a] <= 25)/len(data))
                for a in (*OLD_ARMS, *NEW_ARMS)}

    path = out / "whuf_mist_noaug_rows.csv"
    with path.open("w", newline="") as stream:
        csv_out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)
    emit(out / "whuf_mist_noaug_result.json", dict(status="scored", cases=len(rows), truth_in_pool=35,
         exposure_counts={f: sum(r[f] for r in rows) for f in ("canopus_train", "canopus_val", "canopus_test", "train_or_val")},
         metrics={"all": measures(rows), "not_seen_by_noaug_train_or_validation": measures([r for r in rows if not r["train_or_val"]]),
                  "seen_by_noaug_train_or_validation": measures([r for r in rows if r["train_or_val"]])},
         author_calibration=receipt["native_calibration"], per_query_sha256=digest(path), predictions_sha256=pred_pin,
         scope="Identity overlap uses published real split and both official normalized and source connectivity keys. Exact old-checkpoint exposures remain unknown. The released noaug model uses different architecture and featurization; this is a controlled reranking transfer using unchanged query/candidates, not an isolation of synthetic augmentation effects."))


def build(stage_name, out, assets_seal, seal, asset_version, version):
    import inspect
    import lzma
    import sys
    from textwrap import indent

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    template = run_path(str(HERE.parent / "marlin/build.py"))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE / "catalog_prior.py", ["digest", "emit", "mounted", "checked"])
    constants = ("REVISION", "MODEL", "MODEL_SHA", "SOURCE", "SOURCE_SHA", "COMPACT", "COMPACT_SHA",
                 "POOL", "POOL_SHA", "BASE", "BASE_SHA", "ASSETS", "SLUG", "PINS", "NEW_ARMS", "OLD_ARMS")
    source = "import base64,json,subprocess,sys,tempfile,zlib\nfrom hashlib import sha256\nfrom pathlib import Path\n"
    source += "inputs=Path('/kaggle/input');out=Path('/kaggle/working')\n"
    source += "\n".join(f"{k}={globals()[k]!r}" for k in constants) + "\n" + helpers
    declarations = {"assets": (fetch, stage), "predict": (load_assets, author_threshold, prepare_ms, probabilities, candidate_rank, predict),
                    "grade": (grade,)}
    source += "\n" + "\n".join(inspect.getsource(fn) for fn in declarations[stage_name])
    files = {}
    wheels = []
    kernels = []
    slug = ASSETS
    call = "stage(tmp,out)"
    image = template["IMAGE"]
    scratch = Path("/private/tmp/enveda-whuf-dimer")
    if stage_name != "assets":
        if not assets_seal or len(assets_seal) != 64:
            raise ValueError("Pin the sealed public asset stage")
        kernels = [f"{OWNER}/{ASSETS}/{asset_version}", f"{OWNER}/{POOL}/1"]
        wheels = [common["WHEEL"]]
        source += common["METRIC_BOOTSTRAP"] + "\n"
        slug = SLUG
        call = f"predict(tmp,out,{assets_seal!r})"
        if stage_name == "predict":
            data = (scratch / "whuf_spectra.json").read_bytes()
            if sha256(data).hexdigest() != PINS["whuf_spectra.json"]:
                raise ValueError("Frozen WHUF spectra changed")
            files["whuf_spectra.xz"] = lzma.compress(data, preset=6)
        else:
            if not seal or len(seal) != 64:
                raise ValueError("Pin the sealed blind prediction")
            slug += "-score"
            image = common["IMAGE"]
            kernels.extend([f"{OWNER}/{SLUG}/{version}", f"{OWNER}/{BASE}/1"])
            call = f"grade(tmp,out,{assets_seal!r},{seal!r})"
            pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
            for path in (scratch / "whuf_labels.json", scratch / "identity_groups_private.json", pilot):
                data = path.read_bytes()
                if sha256(data).hexdigest() != PINS[path.name]:
                    raise ValueError("WHUF truth artifact changed")
                files[path.name] = data
            files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
    packed = {name: common["pack"](raw) for name, raw in files.items()}
    block = f"""tmp=Path(temp)
for name,(blob,pin) in {packed!r}.items():
    data=zlib.decompress(base64.b64decode(blob))
    if sha256(data).hexdigest()!=pin:raise ValueError(name)
    (tmp/name).write_bytes(data)
sys.path.insert(0,temp)
{call}
"""
    source += "\nwith tempfile.TemporaryDirectory() as temp:\n"+indent(block,"    ")
    compile(source, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=(stage_name == "assets"), docker_image=image,
                kernel_sources=kernels, dataset_sources=wheels, competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_name", choices=("assets", "predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets-seal")
    parser.add_argument("--seal")
    parser.add_argument("--asset-version", type=int, default=1)
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
