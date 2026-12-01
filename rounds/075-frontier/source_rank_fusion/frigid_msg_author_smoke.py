"""Decode one anonymous MSG feature row with the published 4M MIST and FRIGID weights."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from zipfile import ZipFile

from frigid_train_length_prior import (
    ASSETS, ASSET_PIN, DEPENDENCIES, DEPS_PIN, IMAGE, OLD_FACTORS, OWNER, checked, mounted, prepare_runtime,
)
from pluskal_v80_acquisition_archive import write_package


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-frigid-msg-author-smoke"
REFS = HERE.parents[2] / "data/references"
NATIVE = f"{OWNER}/enveda-075-mist-msg-input-signal-assets/1"
NATIVE_FILE = "mist_msg_native_signal_val_small.npz"
NATIVE_PIN = "6ae7ce63c931d60ed08a76e9eb6c6654c1d404b5dbcfa95b9499b09c3fe21846"
ENCODER_REF = f"{OWNER}/enveda-075-mist-msg-paired-assets/3"
ENCODER_PIN = "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"
ENCODER_SOURCE_PIN = "ef9c7c46d3a782d53dc66809867c28c55ffbd7dbcc46b82e9ecf5c7c117e24b4"
FRIGID_SOURCE_PIN = "d7b35157733dbf17730f22e45ea098d384a9f8be58f5f484924b5825f29719b8"
DLM_PIN = "b6177c2d43448380aba80ff41c01461ea34ca2ca93b213986954c5afb7f0f457"
LENGTH_REF = f"{OWNER}/enveda-075-frigid-msg-train-length/1"
THRESHOLD = 0.18791014701128006
DRAWS = 8
REPORT = "frigid_msg_author_smoke.json"


def smoke():
    from collections import Counter
    import joblib
    import numpy as np
    import torch
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdMolDescriptors

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected chemistry wheel")
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.*")
    began = monotonic()
    with TemporaryDirectory(prefix="frigid-msg-native-") as tmp:
        scratch = Path(tmp)
        seal_path = checked(mounted(ASSETS, "frigid_revised_assets.json"), ASSET_PIN)
        asset = json.loads(seal_path.read_bytes())
        for name, entry in asset["files"].items():
            if name.startswith("frigid-tokenizer/"):
                checked(seal_path.parent / name, entry["sha256"])
        cache = scratch / "cache/models--datamol-io--safe-gpt"
        revision = asset["tokenizer_revision"]
        (cache / "refs").mkdir(parents=True)
        (cache / "refs/main").write_text(revision)
        (cache / "snapshots").mkdir()
        (cache / "snapshots" / revision).symlink_to(seal_path.parent / "frigid-tokenizer", target_is_directory=True)
        os.environ.update(HF_HUB_CACHE=str(cache.parent), HUGGINGFACE_HUB_CACHE=str(cache.parent),
                          TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        with ZipFile(checked(mounted(ASSETS, "frigid-author-source.zip"), FRIGID_SOURCE_PIN)) as archive:
            archive.extractall(scratch, [p for p in archive.namelist() if "/src/dlm/" in p])
        with ZipFile(checked(mounted(ENCODER_REF, "mist_author_source.zip"), ENCODER_SOURCE_PIN)) as archive:
            archive.extractall(scratch)
        decoder_source, = scratch.glob("FRIGID-*/src")
        encoder_source, = [p for p in scratch.glob("*/src") if (p / "mist/models/scaled_mist.py").exists()]
        sys.path[:0] = [str(encoder_source), str(decoder_source)]
        from dlm import sampler as author
        from mist.models.scaled_mist import ScaledMIST
        from mist.utils.chem_utils import vec_to_formula

        decoder = checked(mounted(ASSETS, "DLM.ckpt"), DLM_PIN)

        def strict(path, map_location, **kwargs):
            return author.DLM.load_from_checkpoint(path, map_location="cpu", strict=True, **kwargs)

        fallback = author._load_checkpoint_with_fallback
        author._load_checkpoint_with_fallback = strict
        try:
            sampler = author.Sampler(str(decoder))
        finally:
            author._load_checkpoint_with_fallback = fallback
        if (sampler.model.device.type != "cpu" or sampler.model.ema is None
                or sampler.fingerprint_bits != 4096 or not sampler.model.use_formula_conditioning
                or not sampler.model.use_fingerprint_conditioning):
            raise ValueError("FRIGID decoder lacks its original EMA or dual conditioning")
        checkpoint = torch.load(checked(mounted(ENCODER_REF, "mist_msg_aug.ckpt"), ENCODER_PIN),
                                map_location="cpu", weights_only=False)
        model = ScaledMIST(**checkpoint["config"]["model"]).eval().requires_grad_(False)
        model.load_state_dict(checkpoint["ema_model"], strict=True)
        del checkpoint
        with np.load(checked(mounted(NATIVE, NATIVE_FILE), NATIVE_PIN), allow_pickle=False) as rows:
            map_arrays = {"form_vec": "form_vec", "ion_vec": "ion_vec", "intens": "intens", "types": "peak_type"}
            lengths = rows["lengths"].astype(int)
            if len(lengths) != 12 or np.any(lengths < 5):
                raise ValueError("Expected six public matched-formula pairs")
            row = min(range(0, len(lengths), 2), key=lambda i: float(rows["form_vec"][i, lengths[i]-1].sum()))
            stop = int(lengths[row])
            if rows["peak_type"][row, stop-1] != 3 or int(rows["ion_vec"][row, stop-1]) < 0:
                raise ValueError("Invalid final precursor token")
            formula_raw = vec_to_formula(rows["form_vec"][row, stop-1])
            counts = {e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula_raw)}
            if not counts or not counts.keys() <= set(LENGTH_FEATURES):
                raise ValueError("Unsupported precursor formula for the comparison")
            elements = tuple(e for e in ("C", "H") if e in counts) + tuple(sorted(counts.keys() - {"C", "H"}))
            formula = "".join(e + (str(counts[e]) if counts[e] != 1 else "") for e in elements)
            fp = {}
            for view, indices in (("real", slice(0, stop)), ("precursor_only", slice(stop-1, stop))):
                batch = {name: torch.from_numpy(rows[key][row:row+1, indices].copy()) for name, key in map_arrays.items()}
                batch["form_vec"], batch["intens"] = batch["form_vec"].float(), batch["intens"].float()
                batch["ion_vec"], batch["types"] = batch["ion_vec"].long(), batch["types"].long()
                batch["num_peaks"] = torch.tensor([batch["types"].shape[1]])
                batch["instruments"] = torch.from_numpy(rows["instruments"][row:row+1].copy()).long()
                with torch.inference_mode():
                    posterior, _ = model(batch)
                fp[view] = posterior.detach().cpu().numpy()[0]
                if fp[view].shape != (4096,) or not np.isfinite(fp[view]).all():
                    raise ValueError("Invalid 4M-aug posterior")
        del model
        prior = joblib.load(checked(mounted(LENGTH_REF, "frigid_msg_train_length.joblib"), LENGTH_PIN))
        if tuple(prior["features"]) != LENGTH_FEATURES or len(prior["models"]) != DRAWS:
            raise ValueError("Unexpected train-only length prior")
        heavy = sum(v for k, v in counts.items() if k != "H")
        legacy = np.clip(np.rint(heavy*np.asarray(OLD_FACTORS))+2, 10,
                         sampler.max_position_embeddings).astype(int).tolist()
        vector = [[counts.get(e, 0) for e in LENGTH_FEATURES]]
        learned = np.clip(np.sort(np.rint([prior_model.predict(vector)[0] for prior_model in prior["models"]])),
                          4, sampler.max_position_embeddings).astype(int).tolist()
        results = {}
        for label, lengths, view in (("legacy_real", legacy, "real"), ("learned_real", learned, "real"),
                                     ("learned_precursor", learned, "precursor_only")):
            random.seed(10122)
            np.random.seed(10122)
            torch.manual_seed(10122)
            binary = (fp[view] >= THRESHOLD).astype(np.float32)
            samples = sampler.unified_conditioned_generation(
                formula=formula, fingerprint=binary, num_samples=DRAWS, softmax_temp=1.0, randomness=10.0,
                target_lengths=lengths, min_add_len=2)
            tally, keys = Counter(), set()
            for smiles in samples:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                    continue
                tally["valid"] += 1
                if rdMolDescriptors.CalcMolFormula(mol) != formula:
                    continue
                key = Chem.MolToInchiKey(mol)[:14]
                if len(key) == 14:
                    tally["exact_formula"] += 1
                    keys.add(key)
            results[label] = {"attempts": DRAWS, "decoder_outputs": len(samples), "valid": tally["valid"],
                              "exact_formula": tally["exact_formula"], "unique_exact_formula": len(keys),
                              "active_fp_bits": int(binary.sum()), "sample_lengths": lengths}
            print(label, results[label], flush=True)
    result = {"status": "validated_generation_path", "labels_mounted": False, "competition_submission": False,
              "known_precursor_formula_condition": True, "selected_rows": 1, "encoder_sha256": ENCODER_PIN,
              "decoder_sha256": DLM_PIN, "length_sha256": LENGTH_PIN,
              "original_real_precursor_max_delta": float(np.max(np.abs(fp["real"] - fp["precursor_only"]))),
              "results": results, "elapsed_seconds": monotonic()-began}
    (Path("/kaggle/working") / REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def package(out):
    receipt = json.loads((REFS / "075-frigid-msg-train-length-2026-12-01.json").read_bytes())
    if receipt["status"] != "VERIFIED_LENGTH" or receipt["ref"] != LENGTH_REF:
        raise ValueError("Verified independent train-only length model required")
    constants = ("ASSETS", "ASSET_PIN", "DEPENDENCIES", "DEPS_PIN", "OLD_FACTORS", "NATIVE", "NATIVE_FILE", "NATIVE_PIN",
                 "ENCODER_REF", "ENCODER_PIN", "ENCODER_SOURCE_PIN", "FRIGID_SOURCE_PIN", "DLM_PIN", "LENGTH_REF",
                 "THRESHOLD", "DRAWS", "REPORT")
    config = {name: globals()[name] for name in constants}
    config.update(LENGTH_PIN=receipt["result"]["model_sha256"],
                  LENGTH_FEATURES=("As", "B", "Br", "C", "Cl", "F", "H", "I", "N", "O", "P", "S", "Se", "Si"))
    imports = ("from hashlib import file_digest\nimport json,os,random,re,subprocess,sys\nfrom pathlib import Path\n"
               "from tempfile import TemporaryDirectory\nfrom time import monotonic\nfrom zipfile import ZipFile")
    code = "\n\n".join((imports, "\n".join(f"{name} = {v!r}" for name, v in config.items()),
                        *(getsource(f) for f in (checked, mounted, prepare_runtime, smoke)),
                        'smoke() if os.environ.get("FRIGID_LENGTH_READY") == "1" else prepare_runtime()')) + "\n"
    compile(code, SLUG, "exec")
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, dataset_sources=[],
                kernel_sources=[ASSETS, DEPENDENCIES, NATIVE, ENCODER_REF, LENGTH_REF], competition_sources=[],
                model_sources=[], docker_image=IMAGE)
    return write_package(out, meta, code.encode(), {"output": REPORT, "mode": "author_generation_smoke"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().out)))
