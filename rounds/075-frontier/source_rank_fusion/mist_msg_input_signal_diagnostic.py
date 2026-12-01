"""Diagnose fragment response on the author's native MSG validation compact features."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import posixpath
import tarfile
import tempfile
from urllib.request import Request, urlopen
import zipfile


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
OWNER = "jiyujia"
SLUG = "enveda-075-mist-msg-input-signal"
STAGE_SLUG = SLUG + "-assets"
STAGE_REF = f"{OWNER}/{STAGE_SLUG}/1"
MODEL_REF = f"{OWNER}/enveda-075-mist-msg-paired-assets/3"
REVISION = "48e339be6535546c87ba4f6b81a0f787c2e4ac40"
SOURCE_PIN = "ef9c7c46d3a782d53dc66809867c28c55ffbd7dbcc46b82e9ecf5c7c117e24b4"
ARCHIVE_PIN = "a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35"
ARCHIVE_URL = "https://zenodo.org/api/records/23303289/files/msg_compact.tar.gz/content"
WEIGHTS = {
    "noaug": "6f8df582df36aa4a984f120efee14ee0a62f3a7723caa770b856a6e704236727",
    "aug": "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177",
}
ARRAYS = ("form_vec", "ion_vec", "intens", "peak_type", "lengths", "instruments")
TOKEN_ARRAYS = ARRAYS[:4]
PAIRS = 6
ASSET = "mist_msg_native_signal_val_small.npz"
ASSET_SEAL = "mist_msg_native_signal_val_small_seal.json"
RESULT = "mist_msg_native_input_signal.json"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"


def digest(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def emit(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return digest(path)


def mount(ref, name, pin):
    slug = ref.split("/")[1]
    path, = {p.resolve() for p in INPUT.rglob(name) if slug in p.parts}
    if digest(path) != pin:
        raise ValueError(f"Changed mounted input: {ref}/{name}")
    return path


def stage_compact():
    import numpy as np

    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "msg_compact.tar.gz"
        acquire = Request(ARCHIVE_URL, headers={"User-Agent": "enveda-native-mist-diagnostic/1"})
        with urlopen(acquire, timeout=100) as response, archive.open("wb") as target:
            while chunk := response.read(2 * 1024 * 1024):
                target.write(chunk)
        if digest(archive) != ARCHIVE_PIN:
            raise ValueError("Released MSG compact SHA-256 differs")
        with tarfile.open(archive, "r:gz") as bundle:
            members = {str(PurePosixPath(item.name)): item for item in bundle.getmembers() if item.isfile()}
            key, = (name for name in members if name.endswith("/msg/val/manifest.json"))
            manifest_raw = bundle.extractfile(members[key]).read()
            manifest = json.loads(manifest_raw)
            if manifest["dataset_name"] != "msg_all" or manifest["split"] != "val" or manifest["kind"] != "real_spectrum":
                raise ValueError("Expected the exact public real validation cache")
            base = posixpath.dirname(key)
            groups, rows = {}, []
            for part in manifest["parts"]:
                part_path = posixpath.normpath(posixpath.join(base, part.get("source") or part["path"]))

                def get_array(path):
                    return np.load(io.BytesIO(bundle.extractfile(members[path]).read()), allow_pickle=False)

                features = {name: get_array(f"{part_path}/{name}.npy") for name in ARRAYS}
                positions = (get_array(posixpath.normpath(posixpath.join(base, part["index"])))
                             if part.get("index") else range(part["rows"]))
                for position in positions:
                    fragments = int(features["lengths"][position]) - 1
                    if fragments < 4:
                        continue
                    row = {name: entries[position] for name, entries in features.items()}
                    if int(row["peak_type"][fragments]) != 3 or np.count_nonzero(row["peak_type"] == 3) != 1:
                        raise ValueError("CLS must occur once, as the final valid token")
                    if np.any(row["peak_type"][:fragments] != 0):
                        raise ValueError("Unexpected type for a fragment")
                    group = (tuple(row["form_vec"][fragments].tolist()), int(row["ion_vec"][fragments]),
                             int(row["instruments"]))
                    if group not in groups:
                        groups[group] = row
                        continue
                    first = groups[group]
                    if first is None or np.array_equal(first["form_vec"], row["form_vec"]):
                        continue
                    rows.extend((first, row))
                    groups[group] = None
                    if len(rows) == 2 * PAIRS:
                        break
                if len(rows) == 2 * PAIRS:
                    break
            if len(rows) != 2 * PAIRS:
                raise ValueError("Too few distinct real spectra matched by formula, adduct and instrument")
        target = OUTPUT / ASSET
        np.savez_compressed(target, **{name: np.stack([r[name] for r in rows]) for name in ARRAYS})
        print(emit(OUTPUT / ASSET_SEAL, dict(
            status="sealed", archive_sha256=ARCHIVE_PIN, cache_manifest_sha256=sha256(manifest_raw).hexdigest(),
            asset_sha256=digest(target), pairs=PAIRS, spectra=len(rows), filenames=list(ARRAYS),
            target_arrays_read=False, structure_ids_read=False, competition_input=False,
        )), flush=True)


def offline_probe():
    import numpy as np
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    import subprocess
    import sys
    import torch

    tags = set(sys_tags())
    wheel, = {p.resolve() for p in INPUT.rglob("rdkit-2026.3.3-*.whl")
              if parse_wheel_filename(p.name)[3] & tags}
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)], check=True)
    torch.set_num_threads(4)
    asset_seal = mount(STAGE_REF, ASSET_SEAL, STAGE_PIN)
    stage = json.loads(asset_seal.read_bytes())
    if (stage["status"], stage["spectra"], stage["pairs"], stage["archive_sha256"],
            stage["target_arrays_read"], stage["structure_ids_read"]) != ("sealed", 2 * PAIRS, PAIRS, ARCHIVE_PIN, False, False):
        raise ValueError("Wrong native compact validation sample")
    original_path = mount(STAGE_REF, ASSET, stage["asset_sha256"])
    with np.load(original_path, allow_pickle=False) as original:
        features = {}
        for name in ARRAYS:
            array = original[name]
            # A and B are unchanged original compact rows. C keeps just A's actual CLS.
            views = np.zeros((3 * PAIRS, *array.shape[1:]), dtype=array.dtype)
            views[0::3], views[1::3] = array[0::2], array[1::2]
            if name in TOKEN_ARRAYS:
                positions = original["lengths"][0::2].astype(np.int64) - 1
                views[2::3, 0] = array[2 * np.arange(PAIRS), positions]
            elif name == "lengths":
                views[2::3] = 1
            else:
                views[2::3] = array[0::2]
            features[name] = views

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        src_zip = mount(MODEL_REF, "mist_author_source.zip", SOURCE_PIN)
        with zipfile.ZipFile(src_zip) as source:
            source.extractall(scratch)
        root, = (p for p in scratch.iterdir() if (p / "src/mist/data/input_signal.py").is_file())
        sys.path.insert(0, str(root / "src"))
        from mist.data import input_signal as official

        cache = scratch / "compact"
        part = cache / "part000"
        part.mkdir(parents=True)
        for name, array in features.items():
            np.save(part / f"{name}.npy", array, allow_pickle=False)
        names = [f"pair{i:02d}_{mode}" for i in range(PAIRS) for mode in ("real_a", "real_b", "cls_only")]
        np.save(part / "names.npy", np.asarray(names), allow_pickle=False)
        emit(cache / "manifest.json", dict(schema_version=official.COMPACT_SCHEMA_VERSION, kind="real_spectrum",
                                            dataset_name="msg_all", split="val",
                                            parts=[dict(path=part.name, rows=len(names))]))
        model_result = {}
        author_model = official.ScaledMIST
        for variant, pin in WEIGHTS.items():
            trace, hook_data = {}, {}
            indexed = torch.arange(len(names))

            def factory(**kwargs):
                model = author_model(**kwargs)

                def locate(_module, args):
                    batch, = args
                    lengths = batch["num_peaks"]
                    cls = lengths - 1
                    if not torch.all(batch["types"][indexed, cls] == 3):
                        raise ValueError("Official collate did not preserve the native CLS position")
                    hook_data["cls"] = cls
                    hook_data["fragments"] = torch.arange(batch["types"].shape[1])[None, :] < cls[:, None]

                def initial(_module, args, output):
                    trace["input_cls"] = output[indexed, hook_data["cls"], :].cpu().numpy().copy()

                def attention_hook(stage):
                    def collect(_module, args, output):
                        attention = output[1][indexed, :, hook_data["cls"], :]
                        mass = (attention * hook_data["fragments"][:, None, :]).sum(-1)
                        trace[f"attention_fragments_{stage}"] = mass.cpu().numpy().copy()
                    return collect

                def layer_hook(stage):
                    def collect(_module, args, output):
                        trace[f"layer_{stage}_cls"] = output[0][hook_data["cls"], indexed, :].cpu().numpy().copy()
                    return collect

                def decoded(_module, args, output):
                    for n, intermediate in enumerate(output[1]["intermediate_predictions"]):
                        trace[f"decoder_{n}"] = intermediate.cpu().numpy().copy()

                def encoded(_module, args, output):
                    trace["h0"] = output.cpu().numpy().copy()

                model.register_forward_pre_hook(locate)
                model.encoder.intermediate_layer.register_forward_hook(initial)
                for i, layer in enumerate(model.encoder.peak_attn_layers):
                    layer.self_attn.register_forward_hook(attention_hook(i))
                    layer.register_forward_hook(layer_hook(i))
                model.encoder.register_forward_hook(encoded)
                model.register_forward_hook(decoded)
                return model

            official.ScaledMIST = factory
            prediction_path = scratch / variant
            try:
                report = official.predict_input_signal(
                    checkpoint_path=mount(MODEL_REF, f"mist_msg_{variant}.ckpt", pin),
                    cache_path=cache, output=prediction_path, allow_test_input=False,
                    batch_size=len(names), num_workers=0, device_name="cpu",
                )
            finally:
                official.ScaledMIST = author_model
            if report["target_structure_identifiers_read"] or report["target_ground_truth_fingerprint_arrays_read"]:
                raise ValueError("Unexpected target access in the author's spectrum-only path")
            trace["posterior"] = np.load(prediction_path / "probabilities.npy", allow_pickle=False)
            differences = {}
            for stage_name, values in trace.items():
                if stage_name.startswith("attention_fragments_"):
                    observed = np.concatenate((values[0::3].ravel(), values[1::3].ravel()))
                    differences[stage_name] = dict(real_min=float(observed.min()), real_median=float(np.median(observed)),
                                                   real_max=float(observed.max()), cls_only_max=float(values[2::3].max()))
                    continue
                differences[stage_name] = {
                    "same_form_real_a_b": np.abs(values[0::3] - values[1::3]).max(axis=1).tolist(),
                    "same_form_real_a_cls_only": np.abs(values[0::3] - values[2::3]).max(axis=1).tolist(),
                }
            posterior = trace["posterior"]
            top = np.argsort(-posterior, axis=1, kind="stable")[:, :32]
            differences["top32_overlap"] = {
                "same_form_real_a_b": [len(set(a) & set(b)) for a, b in zip(top[0::3], top[1::3], strict=True)],
                "same_form_real_a_cls_only": [len(set(a) & set(b)) for a, b in zip(top[0::3], top[2::3], strict=True)],
            }
            model_result[variant] = dict(predictor_manifest=report, diagnostics=differences)
    result = dict(status="verified", asset_seal_sha256=STAGE_PIN, checkpoint_sha256=WEIGHTS,
                  author_source_sha256=SOURCE_PIN, official_predictor=True, labels_read=False,
                  grounded_pairs=PAIRS, original_sequence_lengths=features["lengths"].tolist(),
                  models=model_result, competition_input=False, competition_submission=False)
    print(emit(OUTPUT / RESULT, result), flush=True)


def build(mode, output, seal=None):
    staging = mode == "stage"
    if not staging and (seal is None or len(seal) != 64):
        raise ValueError("Offline mode requires the exact stage receipt")
    filename, slug = "run.py", STAGE_SLUG if staging else SLUG
    code = Path(__file__).read_text().rsplit('\nif __name__ == "__main__":', 1)[0] + "\n"
    code += "stage_compact()\n" if staging else f"STAGE_PIN = {seal!r}\noffline_probe()\n"
    compile(code, filename, "exec")
    output.mkdir(exist_ok=False, parents=True)
    (output / filename).write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file=filename, language="python",
                kernel_type="script", is_private=True, enable_gpu=False, enable_internet=staging,
                dataset_sources=[] if staging else ["metric/rdkit-2026-3-3-wheel/1"],
                competition_sources=[], docker_image=IMAGE,
                kernel_sources=[] if staging else [STAGE_REF, MODEL_REF])
    emit(output / "kernel-metadata.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "probe"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    build(args.mode, args.output, args.seal)
