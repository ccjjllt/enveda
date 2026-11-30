"""Run the revised MS-GPT model on four frozen, anonymous WHUF spectra."""

from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
from omegaconf import OmegaConf
from peft import PeftModel
from rdkit import RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
import torch

from formula_blind import ELEMENTS, PROTON, enumerate_formulas, hill_formula
from metric_keys import identity_function
from ms_gpt.data.mist_inputs import prepare_mist_batch
from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec, load_molecule_tokenizer
from ms_gpt.data.posterior_queries import construct_queries
from ms_gpt.models.conditional_mlm import (
    ConditionalMoleculeLanguageModel,
    normalize_mlm_checkpoint_state_dict,
)
from ms_gpt.models.mist_official_encoder import MIST
from ms_gpt.pipeline.postprocessing import CandidateRanker, candidate_record, decode_safe
from ms_gpt.utils.mol_repair import molecule_data


def annotate(scan, formula):
    elements = {el: int(count or 1) for el, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}
    bounds = np.array([elements.get(el, 0) for el in ELEMENTS], dtype=np.int32)
    if not set(elements) <= set(ELEMENTS):
        raise ValueError(f"Unsupported blind formula {formula}")
    peaks = [(mz, intensity) for mz, intensity in scan["peaks"]
             if 20 <= mz <= scan["precursor_mz"] - 1.5 and intensity > 0]
    annotations = {"formula": [], "inten": []}
    for mz, intensity in sorted(peaks, key=lambda peak: (-peak[1], peak[0])):
        rows, residuals = enumerate_formulas(mz - PROTON, mz * 20e-6, bounds, 0)
        if len(rows):
            annotations["formula"].append(hill_formula(rows[np.argmin(residuals)]))
            annotations["inten"].append(intensity)
        if len(annotations["formula"]) == 10:
            break
    return {"formula": formula, "adduct": scan["ion_type"], "peak_formula": annotations}


def draw(decoder, tokenizer, queries, formula, chunk_queries, repeats, calls, max_length, device):
    sequences = []
    for queries_batch in np.array_split(queries, max(1, len(queries) // chunk_queries)):
        formula_batch = np.repeat(formula_str_to_vec(formula)[None, :], len(queries_batch), axis=0)
        for _ in range(calls):
            ids = decoder.generate(
                fingerprint=torch.as_tensor(queries_batch, device=device),
                formula_vec=torch.as_tensor(formula_batch, device=device),
                max_len=max_length, temperature=1.0, top_k=50, top_p=0.95,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                num_samples=repeats,
            )
            for row in ids.tolist():
                if tokenizer.eos_token_id in row:
                    row = row[:row.index(tokenizer.eos_token_id)]
                sequences.append(tokenizer.decode(row, skip_special_tokens=True))
    return sequences


def run(assets, local, out):
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A Kaggle T4 is required for this paired run")
    device = torch.device("cuda:0")
    seal = json.loads((local / "formula_seal.json").read_bytes())
    scans = (local / "anonymous_spectra.json").read_bytes()
    ranks = (local / "formula_ranks.json").read_bytes()
    if (sha256(scans).hexdigest(), sha256(ranks).hexdigest()) != (seal["input_sha256"], seal["ranks_sha256"]):
        raise ValueError("Anonymous spectra or blind formula ranks differ")
    scans, ranks = json.loads(scans), json.loads(ranks)
    if len(scans) != 4 or {row["query_id"] for row in scans} != ranks.keys():
        raise ValueError("Unexpected comparison roster")
    if any((row["ion_type"], row["polarity"]) != ("[M+H]+", "Positive") for row in scans):
        raise ValueError("Unexpected ion for this encoder and cohort")

    start = monotonic()
    src = assets / "msgpt-source"
    config = OmegaConf.load(src / "configs/mlm_pretraining.yaml")
    profile_path = src / "density_calibration/mist_official/canonical_band.json"
    profile = json.loads(profile_path.read_bytes())["benchmarks"]["nplib1"]
    band = (profile["threshold_low"], profile["threshold_high"])
    models = assets / "models"
    tokenizer = load_molecule_tokenizer(str(models / "safe_gpt_base"))
    decoder = ConditionalMoleculeLanguageModel.from_config(config, len(tokenizer), dropout=0.0)
    weights = torch.load(models / "mlm/ms_gpt_mlm.pt", map_location="cpu", weights_only=True)
    decoder.load_state_dict(normalize_mlm_checkpoint_state_dict(weights), strict=True)
    del weights
    decoder = PeftModel.from_pretrained(decoder, models / "nplib1", is_trainable=False).merge_and_unload()
    decoder = decoder.to(device).eval()
    encoder = MIST(models / "mist/mist_official/mist_nplib1.pt").to(device)
    torch.cuda.synchronize()
    cold_seconds = monotonic() - start
    normalize = identity_function()
    output = {}
    for scan in sorted(scans, key=lambda row: row["query_id"]):
        query = scan["query_id"]
        row = output[query] = {"arms": {}}
        if not ranks[query]:
            row["status"] = "no_blind_formula"
            continue
        proposal = ranks[query][0]
        if proposal["rank"] != 1:
            raise ValueError("Blind formula ranks are unordered")
        formula = proposal["formula"]
        features = annotate(scan, formula)
        fragments = features["peak_formula"]["formula"]
        row.update(formula=formula, assigned_fragments=len(fragments), status="encoded")
        if not fragments:
            row["status"] = "no_annotated_fragments"
            continue
        batch = prepare_mist_batch([features], max_peaks=profile["max_fragment_peaks"], device=device)
        posterior = encoder.predict(batch).float().cpu().numpy().reshape(-1)
        if posterior.shape != (4096,) or not np.isfinite(posterior).all() or not np.all((posterior >= 0) & (posterior <= 1)):
            raise ValueError("Expected 4096 finite MIST probabilities")
        ranker = CandidateRanker(posterior, band)
        neutral = scan["precursor_mz"] - PROTON
        for arm, method, count, chunk, repeats, calls in (
            ("band", "density_calibrated_band", 16, 4, 4, 1),
            ("point", "point", 1, 1, 16, 4),
        ):
            queries = construct_queries(
                method, posterior, num_queries=count, threshold=profile["density_match_threshold"],
                threshold_low=band[0], threshold_high=band[1],
            )
            torch.manual_seed(int.from_bytes(sha256(f"whuf-msgpt-1128|{query}".encode()).digest()[:4], "big"))
            torch.cuda.synchronize()
            start = monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                sequences = draw(decoder, tokenizer, queries, formula, chunk, repeats, calls,
                                 config.model.max_seq_len, device)
            torch.cuda.synchronize()
            seconds = monotonic() - start
            if len(sequences) != 64:
                raise ValueError("Both arms must complete exactly 64 draws")
            decoded = [smiles for seq in sequences if (smiles := decode_safe(seq))]
            exact_draws = sum(bool(data and data["formula"] == formula and
                                   abs(CalcExactMolWt(data["mol"]) / neutral - 1) <= 10e-6)
                              for smiles in decoded if (data := molecule_data(smiles)))
            ranked, seen = [], set()
            for mol in ranker.rank_smiles(decoded, formula, top_k=25):
                ppm = (CalcExactMolWt(mol) / neutral - 1) * 1e6
                candidate = candidate_record(mol)
                identity = normalize(candidate["smiles"])
                if abs(ppm) > 10 or identity is None or identity in seen:
                    continue
                seen.add(identity)
                candidate.update(rank=len(ranked) + 1, key=identity[0], heavy=identity[1], mass_error_ppm=ppm)
                ranked.append(candidate)
            row["arms"][arm] = dict(draws=len(sequences), decoded=len(decoded), exact_mass_formula_draws=exact_draws,
                                    seconds=seconds, query_on_bits=queries.sum(axis=1).astype(int).tolist(),
                                    ranked=ranked)
            print(query, arm, round(seconds, 2), len(decoded), exact_draws, len(ranked), flush=True)
    path = out / "msgpt_whuf_predictions.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    receipt = dict(
        status="sealed", predictions_sha256=sha256(path.read_bytes()).hexdigest(),
        driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        formula_ranks_sha256=seal["ranks_sha256"], spectra_sha256=seal["input_sha256"],
        manifest_sha256=sha256((assets / "manifest.json").read_bytes()).hexdigest(),
        device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device), cold_seconds=cold_seconds,
        queries=len(scans), tolerance_ppm=10, draws_per_arm_per_query=64,
        official_mist_step=encoder.checkpoint_step,
    )
    (out / "msgpt_whuf_seal.json").write_text(json.dumps(receipt, indent=2) + "\n")
