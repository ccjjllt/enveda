"""在获得严格谱系排除的 MB110 上比较实测谱和位移谱。"""

import hashlib
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from diffms_fp2mol_pilot import (
    ASSET_SLUG, DECODER_PIN, FREEZE_SLUG, OUTPUT, ROSTER_PIN, SOURCE, SOURCE_PIN,
    check, decoder_bundle, dependencies, file_pin, formula_graph, mounted, rank,
)


QUERY_SLUG = "enveda-075-mb110-native-ce-query"
QUERY_PIN = "626d355e2c682172f9e49d5e0d6bc1153f56a10a3fef593c8de7919a20dfb7b0"
AUDIT_SLUG = "enveda-075-diffms-mb110-mist-overlap"
POSTERIOR_SLUG = "enveda-075-diffms-mb110-mist-posteriors"
MIST_PIN = "6f8df582df36aa4a984f120efee14ee0a62f3a7723caa770b856a6e704236727"
DRAWS = 8
CONDITIONAL_PILOT_CASES = 4
ACTIVE_BITS = 32
ARMS = ("measured", "shifted")


def verify_morgan_semantics():
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    open_controls = ("CCO", "C1CCCCC1", "c1ccccc1O", "CC(N)C(=O)O", "O=C(O)c1ccc(O)cc1", "CCOC(=O)C")
    generator = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    for literal in open_controls:
        molecule = Chem.MolFromSmiles(literal)
        source = np.asarray(generator.GetFingerprint(molecule), dtype=bool)
        target = np.asarray(GetMorganFingerprintAsBitVect(molecule, 2, nBits=2048), dtype=bool)
        if not np.array_equal(source[:2048] | source[2048:], target):
            raise ValueError("The released encoder and decoder Morgan layouts do not fold identically")
    return len(open_controls)


def sealed_scans():
    import pyarrow.parquet as pq

    asset = json.loads(mounted(AUDIT_SLUG, "diffms_mb110_mist_provenance.json").read_bytes())
    if (asset["status"] != "sealed" or asset["labels_exported"] or asset["roster_sha256"] != ROSTER_PIN
            or asset["training_roster_sha256"] != "4e9b65cbdd6be420bf1e4461797fe3acce64501f150d8390eddf1ea16a73e29c"):
        raise ValueError("Expected independent strict released-MIST overlap exclusion")
    approved = json.loads(check(mounted(AUDIT_SLUG, "diffms_mb110_mist_eligible.json"), asset["eligible_sha256"]).read_bytes())
    roster = json.loads(check(mounted(FREEZE_SLUG, "diffms_mb110_roster.json"), ROSTER_PIN).read_bytes())
    if len(set(approved)) != asset["eligible"] or not set(approved) <= roster.keys() or not approved:
        raise ValueError("No verified held-out spectra for independent MIST")
    selected = {roster[mid]["spectrum_id"]: mid for mid in approved}
    table = check(mounted(QUERY_SLUG, "test.parquet"), QUERY_PIN)
    scans = pq.read_table(table, columns=["spectrum_id", "adduct", "precursor_mz", "instrument_type",
                                         "ms2_mzs", "ms2_normalized_intensities"]).to_pylist()
    selected_scans = {selected[scan["spectrum_id"]]: scan for scan in scans if scan["spectrum_id"] in selected}
    if selected_scans.keys() != set(approved) or any(scan["adduct"] != "[M+H]+" for scan in selected_scans.values()):
        raise ValueError("Approved cases must have their original protonated measured scan")
    return {mid: (roster[mid], selected_scans[mid]) for mid in sorted(approved)}, asset["eligible_sha256"]


def assignments(scratch, scans, include_matched_wrong=False):
    import numpy as np
    from src.mist import utils
    from src.mist.data.data import Spectra
    from src.mist.data.featurizers import PeakFormula

    folder = scratch / "subformulae"
    folder.mkdir()
    metadata = {}
    for mid, (roster, scan) in scans.items():
        streams = [("measured", 0., scan), ("shifted", roster["fragment_shift_da"], scan)]
        if include_matched_wrong:
            options = [(abs(other["precursor_mz"] - scan["precursor_mz"]), donor, other)
                       for donor, (_, other) in scans.items()
                       if donor != mid and other["instrument_type"] == scan["instrument_type"]
                       and other["ms2_mzs"] != scan["ms2_mzs"]
                       and abs(other["precursor_mz"] - scan["precursor_mz"]) <= scan["precursor_mz"] * 1e-5]
            if options:
                _, _, other = min(options, key=lambda item: item[:2])
                streams.append(("matched_wrong", 0., other))
        for arm, shift, spectrum in streams:
            peaks = np.column_stack((spectrum["ms2_mzs"], spectrum["ms2_normalized_intensities"])).astype("float64")
            peaks[:, 0] += shift
            precursor = scan["precursor_mz"]
            allowed = ((peaks[:, 0] > 0) & (peaks[:, 0] <= precursor + 1) & (peaks[:, 1] > 0)
                       & np.isfinite(peaks).all(axis=1))
            data = utils.process_spec_file({"parentmass": precursor}, [("ms2", peaks[allowed])], max_peaks=60)
            name, formula = f"{mid}_{arm}", roster["formula"]
            assignment = utils.get_output_dict(name, data, formula, "ppm", 20., "[M+H]+")
            (folder / f"{name}.json").write_text(json.dumps(assignment))
            n_fragments = len((assignment["output_tbl"] or {}).get("formula", []))
            metadata[name] = (Spectra(spectra_name=name, spectra_formula=formula,
                                      instrument=str(scan["instrument_type"])), n_fragments)
    return PeakFormula(subform_folder=str(folder), max_peaks=10, cls_type="ms1", inten_transform="float"), metadata


def fingerprint(encoder, features, spectrum, device):
    import torch

    data = features.collate_fn([features.featurize(spectrum, train_mode=False)])
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    fp, _ = encoder(data)
    if tuple(fp.shape) != (1, 4096) or not (torch.isfinite(fp).all() and (fp >= 0).all() and (fp <= 1).all()):
        raise ValueError("Independent MIST did not yield 4096 fingerprint probabilities")
    return fp[0].float().cpu()


def fold_fp(fp):
    import torch

    left, right = fp.chunk(2)
    probabilities = 1 - (1 - left) * (1 - right)
    ranking = torch.argsort(probabilities, descending=True, stable=True)
    result = torch.zeros(2048)
    result[ranking[:ACTIVE_BITS]] = 1
    return result.cpu()


def posterior_main():
    dependencies()
    import numpy as np
    import torch
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected exact held-out scoring RDKit")
    controls = verify_morgan_semantics()
    scans, eligibility_sha = sealed_scans()
    arms = (*ARMS, "matched_wrong")
    posteriors, fragment_counts = {arm: [] for arm in arms}, {arm: [] for arm in arms}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        archive = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
        with tarfile.open(archive) as source:
            source.extractall(scratch, filter="data")
        repo = scratch / f"DiffMS-{SOURCE}"
        sys.path[:0] = [str(repo), str(repo / "src")]
        from src.mist.models.checkpoint import load_mist_checkpoint

        encoder = load_mist_checkpoint(check(mounted(ASSET_SLUG, "mist_msg_noaug.ckpt"), MIST_PIN))
        features, metadata = assignments(scratch, scans, include_matched_wrong=True)
        with torch.inference_mode():
            for mid in scans:
                for arm in arms:
                    match = metadata.get(f"{mid}_{arm}")
                    spectrum, n_fragments = match if match else (None, -1)
                    values = (fingerprint(encoder, features, spectrum, "cpu").numpy()
                              if match else np.full(4096, np.nan, dtype=np.float32))
                    posteriors[arm].append(values)
                    fragment_counts[arm].append(n_fragments)
    path = OUTPUT / "diffms_mb110_mist_posteriors.npz"
    np.savez_compressed(path, mids=np.asarray(list(scans)), formulas=np.asarray([row["formula"] for row, _ in scans.values()]),
                        **{arm: np.stack(posteriors[arm]) for arm in arms},
                        **{f"{arm}_fragments": np.asarray(fragment_counts[arm]) for arm in arms})
    report = {"cases": len(scans), "morgan_semantic_controls": controls, "fingerprint_bits": 4096,
              "mist_sha256": MIST_PIN, "eligible_sha256": eligibility_sha, "posteriors_sha256": file_pin(path),
              "labels_mounted": False, "available_cases": {arm: sum(count >= 0 for count in fragment_counts[arm]) for arm in arms},
              "assigned_fragments": {arm: sum(max(0, count) for count in fragment_counts[arm]) for arm in arms}}
    (OUTPUT / "diffms_mb110_mist_posteriors.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def bridge_diagnostics():
    dependencies()
    import torch

    torch.set_num_threads(4)
    scans, eligibility_sha = sealed_scans()
    selected = sorted(scans, key=lambda mid: hashlib.sha256(mid.encode()).digest())[:4]
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        archive = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
        with tarfile.open(archive) as source:
            source.extractall(scratch, filter="data")
        repo = scratch / f"DiffMS-{SOURCE}"
        sys.path[:0] = [str(repo), str(repo / "src")]
        from src.mist.models.checkpoint import load_mist_checkpoint

        encoder = load_mist_checkpoint(check(mounted(ASSET_SLUG, "mist_msg_noaug.ckpt"), MIST_PIN))
        features, metadata = assignments(scratch, {mid: scans[mid] for mid in selected})
        for mid in selected:
            record, models_out, hidden_out, activations = {}, {}, {}, {}
            for arm in (*ARMS, "formula_only", "mask_formula_key"):
                spectrum, _ = metadata[f"{mid}_{arm if arm in ARMS else 'measured'}"]
                batch = features.collate_fn([features.featurize(spectrum, train_mode=False)])
                token_types = batch["types"][0]
                cls, = (token_types == 3).nonzero().flatten().tolist()
                if arm == "formula_only":
                    for key in ("form_vec", "ion_vec", "intens", "types"):
                        batch[key] = batch[key][:, cls:cls + 1]
                    batch["num_peaks"] = torch.ones_like(batch["num_peaks"])
                    cls = 0
                    token_types = batch["types"][0]
                if arm == "mask_formula_key" and len(token_types) == 1:
                    continue
                attention = []
                stage_outputs = {}

                def trace(_module, _args, options, output):
                    weights = output[1][0, :, cls]
                    attention.append({"masked_keys": int(options["key_padding_mask"].sum()),
                                      "mean_cls_to_fragment_weight": float(weights[:, token_types != 3].sum(1).mean()),
                                      "max_cls_to_fragment_weight": float(weights[:, token_types != 3].sum(1).max())})

                def block_precursor_key(_, args, options):
                    mask = options["key_padding_mask"].clone()
                    mask[:, cls] = True
                    return args, {**options, "key_padding_mask": mask}

                def capture(name, batch_first=False):
                    def save_stage(_module, _args, output):
                        tensor = output[0] if isinstance(output, tuple) else output
                        stage_outputs[name] = (tensor[0, cls] if batch_first else tensor[cls, 0]).detach().clone()
                    return save_stage

                layers = list(encoder.encoder.peak_attn_layers)
                hooks = [encoder.encoder.intermediate_layer.register_forward_hook(capture("token_embedding", True))]
                for index, layer in enumerate(layers, 1):
                    hooks.append(layer.self_attn.register_forward_hook(trace, with_kwargs=True))
                    hooks.append(layer.self_attn.register_forward_hook(capture(f"layer_{index}_attention_value")))
                    hooks.append(layer.norm1.register_forward_hook(capture(f"layer_{index}_norm1")))
                    hooks.append(layer.norm2.register_forward_hook(capture(f"layer_{index}_norm2")))
                if arm == "mask_formula_key":
                    hooks.extend(layer.self_attn.register_forward_pre_hook(block_precursor_key, with_kwargs=True)
                                 for layer in layers)
                with torch.inference_mode():
                    predicted, aux = encoder(batch)
                for hook in hooks:
                    hook.remove()
                models_out[arm], hidden_out[arm] = predicted, aux["h0"]
                activations[arm] = stage_outputs
                record[arm] = {"fragment_tokens": int((token_types != 3).sum()),
                               "num_peaks": int(batch["num_peaks"][0]), "attention_layers": attention}
            for arm in models_out.keys() - {"measured"}:
                record[arm]["max_abs_posterior_vs_measured"] = float((models_out[arm] - models_out["measured"]).abs().max())
                record[arm]["max_abs_hidden_vs_measured"] = float((hidden_out[arm] - hidden_out["measured"]).abs().max())
                record[arm]["stage_max_abs_vs_measured"] = {
                    name: float((value - activations["measured"][name]).abs().max())
                    for name, value in activations[arm].items()
                }
            result[mid] = record
    report = {"cases": result, "checkpoint_sha256": MIST_PIN, "eligible_sha256": eligibility_sha, "labels_mounted": False}
    (OUTPUT / "diffms_mb110_mist_bridge_diagnostics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report), flush=True)


def main():
    dependencies()
    import numpy as np
    import torch
    from rdkit import RDLogger, rdBase
    from torch_geometric.data import Batch

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected exact held-out scoring RDKit")
    torch.set_num_threads(4)
    controls = verify_morgan_semantics()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans, eligibility_sha = sealed_scans()
    posterior_report = json.loads(mounted(POSTERIOR_SLUG, "diffms_mb110_mist_posteriors.json").read_bytes())
    posterior_pin = posterior_report["posteriors_sha256"]
    if (posterior_report["labels_mounted"] or posterior_report["mist_sha256"] != MIST_PIN
            or posterior_report["eligible_sha256"] != eligibility_sha or posterior_report["cases"] != len(scans)):
        raise ValueError("Incorrect or unsealed independent MIST posteriors")
    with np.load(check(mounted(POSTERIOR_SLUG, "diffms_mb110_mist_posteriors.npz"), posterior_pin), allow_pickle=False) as npz:
        if npz["mids"].tolist() != list(scans) or npz["formulas"].tolist() != [row["formula"] for row, _ in scans.values()]:
            raise ValueError("Posterior lookup changed the roster or conditioning formulas")
        vectors = {arm: torch.from_numpy(npz[arm]) for arm in ARMS}
        assigned = {arm: npz[f"{arm}_fragments"].tolist() for arm in ARMS}
    items = list(scans.items())
    coverage = len(items)
    selected = sorted(range(coverage), key=lambda index: hashlib.sha256(items[index][0].encode()).digest())[:CONDITIONAL_PILOT_CASES]
    predictions, distinct_fp, start = {}, 0, time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        decoder = decoder_bundle(scratch).to(device)
        with torch.inference_mode():
            for idx in selected:
                mid, (row, _) = items[idx]
                formula = row["formula"]
                seed = int.from_bytes(hashlib.sha256(mid.encode()).digest()[:4], "big")
                bits = {}
                predictions[mid] = {}
                for arm in ARMS:
                    bits[arm] = fold_fp(vectors[arm][idx])
                    torch.manual_seed(seed)
                    molecules = []
                    for _ in range(DRAWS // 8):
                        batch = Batch.from_data_list([formula_graph(formula, bits[arm]) for _ in range(8)]).to(device)
                        molecules.extend(decoder.sample_batch(batch))
                    result = rank(molecules, formula)
                    predictions[mid][arm] = {**result, "assigned_fragments": assigned[arm][idx]}
                distinct_fp += not torch.equal(bits["measured"], bits["shifted"])
                print(f"{mid}: exact draws {predictions[mid]['measured']['exact_formula']}/{predictions[mid]['shifted']['exact_formula']}", flush=True)
    path = OUTPUT / "diffms_mb110_conditional_predictions.json"
    path.write_text(json.dumps(predictions, sort_keys=True) + "\n")
    report = {
        "cases": len(predictions), "eligible_cases": coverage, "draws_per_case_per_arm": DRAWS,
        "selection": "Ascending SHA256 of anonymous query ID", "active_bits_each": ACTIVE_BITS, "morgan_semantic_controls": controls,
        "distinct_measured_shifted_fingerprints": distinct_fp, "device": str(device), "seconds": time.perf_counter() - start,
        "decoder_sha256": DECODER_PIN, "mist_sha256": MIST_PIN, "eligible_sha256": eligibility_sha, "labels_mounted": False,
        "posteriors_sha256": posterior_pin,
        "predictions_sha256": file_pin(path), "totals": {arm: {name: sum(row[arm][name] for row in predictions.values())
                                                              for name in ("valid_connected", "exact_formula", "assigned_fragments")} for arm in ARMS},
    }
    (OUTPUT / "diffms_mb110_conditional.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
