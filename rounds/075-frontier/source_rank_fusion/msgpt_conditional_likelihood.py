"""Score author MS-GPT SAFE candidates without sampling or loading a spectrum encoder."""

from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
SLUG = "casmi26-ms-gpt-20261031-public-assets"
MANIFEST_SHA = "bbadf84786bd6258f521286e61690ddacfa13bfd1f2725b264d911b09643bcc8"
AUTHOR_REVISION = "ec032f87dcaa54c6380176c2f959e11335440ae5"
RESULT = "msgpt_conditional_likelihood.json"
MODEL_PATH = "models/mlm/ms_gpt_mlm.pt"
SLICES = (
    ("C4H10O", ("CCCCO", "CCC(C)O", "CCOCC", "CC(C)(C)O")),
    ("C4H8O2", ("CCCC(=O)O", "CCOC(C)=O", "CC(C)C(=O)O", "CCC(=O)OC")),
    ("C7H8O", ("COc1ccccc1", "Cc1ccccc1O", "Cc1cccc(O)c1", "Cc1ccc(O)cc1")),
    ("C8H10O2", ("COc1ccccc1OC", "COc1cccc(OC)c1", "COc1ccc(OC)cc1", "CCc1ccc(O)c(O)c1")),
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def asset_root():
    manifest, = {p.resolve() for p in INPUT.rglob("manifest.json") if SLUG in p.parts}
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Unexpected MS-GPT public asset manifest")
    document = json.loads(manifest.read_bytes())
    if document["msgpt_revision"] != AUTHOR_REVISION:
        raise ValueError("Unexpected MS-GPT source revision")
    entries = document["files"]
    for name in entries:
        if name == MODEL_PATH or name.startswith(("models/safe_gpt_base/", "msgpt-source/", "wheels/")):
            path = manifest.parent / name
            if path.stat().st_size != entries[name]["bytes"] or digest(path) != entries[name]["sha256"]:
                raise ValueError(f"Modified public asset {name}")
    return manifest.parent, entries


def install_and_run(entry_flag):
    assets, _ = asset_root()
    # This run opens the structure decoder and ignores spectral checkpoints and adapters.
    wheel_group = INPUT.rglob("rdkit-2026.3.3-*.whl")
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    rdkit_wheel, = {
        p.resolve() for p in wheel_group
        if "rdkit-2026-3-3-wheel" in p.parts and f"-{abi}-{abi}-" in p.name and "x86_64" in p.name
    }
    wheels = sorted(p for p in (assets / "wheels").glob("*.whl")
                    if not p.name.startswith(("peft-", "accelerate-")))
    with TemporaryDirectory(prefix="msgpt-likelihood-") as folder:
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-index",
                        "--no-deps", "--target", folder, *map(str, [*wheels, rdkit_wheel])], check=True)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((folder, str(assets / "msgpt-source/src"))),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), entry_flag], env=env, check=True)


def rank_at(scores, index):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order.index(index) + 1


def load_decoder(assets):
    from omegaconf import OmegaConf
    import torch
    from ms_gpt.data.mlm_pretraining_dataset import load_molecule_tokenizer
    from ms_gpt.models.conditional_mlm import (
        ConditionalMoleculeLanguageModel,
        normalize_mlm_checkpoint_state_dict,
    )

    torch.set_num_threads(2)
    models = assets / "models"
    config = OmegaConf.load(assets / "msgpt-source/configs/mlm_pretraining.yaml")
    tokenizer = load_molecule_tokenizer(str(models / "safe_gpt_base"))
    decoder = ConditionalMoleculeLanguageModel.from_config(config, len(tokenizer), dropout=0.0).eval()
    weights = torch.load(assets / MODEL_PATH, map_location="cpu", weights_only=True)
    decoder.load_state_dict(normalize_mlm_checkpoint_state_dict(weights), strict=True)
    del weights
    print("Strict author decoder load complete", flush=True)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Pinned SAFE tokenizer has no BOS/EOS")
    return decoder, tokenizer, config.model.max_seq_len


def tokenize_candidate(mol, tokenizer, encoder, max_tokens):
    from rdkit import Chem
    import safe

    representation = encoder.encoder(mol, canonical=True, allow_empty=True)
    restored = safe.decode(representation, as_mol=True, ignore_errors=True)
    if restored is None or Chem.MolToInchiKey(restored)[:14] != Chem.MolToInchiKey(mol)[:14]:
        raise ValueError("SAFE round trip does not preserve structure")
    interior = tokenizer.encode(representation, add_special_tokens=False)
    if not interior or set(interior) & {tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id}:
        raise ValueError("Unexpected special token embedded in SAFE")
    result = [tokenizer.bos_token_id, *interior, tokenizer.eos_token_id]
    if len(result) > max_tokens:
        raise ValueError("SAFE candidate exceeds author model limit")
    return result


def prepare_token_batch(sequences, formula, eos):
    import numpy as np
    import torch
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec

    size, width = len(sequences), max(map(len, sequences))
    ids = torch.full((size, width), eos, dtype=torch.long)
    attention = torch.zeros((size, width), dtype=torch.float32)
    for row, seq in enumerate(sequences):
        ids[row, :len(seq)] = torch.tensor(seq)
        attention[row, :len(seq)] = 1
    labels = ids.masked_fill(attention == 0, -100)
    formula_vec = torch.as_tensor(np.repeat(formula_str_to_vec(formula)[None], size, axis=0)).float()
    return ids, attention, labels, formula_vec


def teacher_scores(decoder, batch, fp):
    import torch

    ids, attention, labels, formula_vec = batch
    f = torch.as_tensor(fp).float().expand(len(ids), -1)
    prediction = decoder(ids, f, formula_vec, attention_mask=attention, labels=labels)
    logp = prediction.logits[:, :-1].float().log_softmax(-1)
    logp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    mask = attention[:, 1:].bool()
    seq_logp = logp.masked_fill(~mask, 0).sum(1)
    if not torch.isfinite(seq_logp).all():
        raise ValueError("Nonfinite SAFE candidate likelihood")
    loss_error = float((prediction.loss + seq_logp.sum() / mask.sum()).abs())
    if loss_error > 2e-5:
        raise ValueError("Manual token path and author shifted cross entropy differ")
    return seq_logp, loss_error


def run():
    from collections import defaultdict
    from statistics import mean

    import numpy as np
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from safe.converter import SAFEConverter
    import torch

    start = monotonic()
    assets, entries = asset_root()
    decoder, tokenizer, max_tokens = load_decoder(assets)
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Pinned metric RDKit missing")
    fp_model = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    safe_encoder = SAFEConverter(slicer="brics")
    ranks = defaultdict(list)
    cases = []
    max_loss_error = 0.0
    max_causal_error = 0.0
    with torch.inference_mode():
        for formula, smiles in SLICES:
            mols = [Chem.MolFromSmiles(s) for s in smiles]
            keys = [Chem.MolToInchiKey(m)[:14] for m in mols]
            if len(set(keys)) != len(mols) or any(rdMolDescriptors.CalcMolFormula(m) != formula for m in mols):
                raise ValueError("The technical panel does not contain distinct same-formula structures")
            tokens = [tokenize_candidate(mol, tokenizer, safe_encoder, max_tokens) for mol in mols]
            size = len(mols)
            batch = prepare_token_batch(tokens, formula, tokenizer.eos_token_id)
            ids, attention, _, formula_vec = batch
            counts = attention[:, 1:].sum(1).int()
            fps = np.stack([fp_model.GetFingerprintAsNumPy(m) for m in mols]).astype(np.float32)
            zero, err = teacher_scores(decoder, batch, np.zeros_like(fps[0]))
            max_loss_error = max(max_loss_error, err)
            first = decoder(ids[:1], torch.as_tensor(fps[:1]), formula_vec[:1],
                            attention_mask=attention[:1]).logits[0, :2]
            changed = ids[:1].clone()
            changed[0, 2] = (changed[0, 2] + 1) % len(tokenizer)
            second = decoder(changed, torch.as_tensor(fps[:1]), formula_vec[:1],
                             attention_mask=attention[:1]).logits[0, :2]
            max_causal_error = max(max_causal_error, float((first - second).abs().max()))
            for index, reference in enumerate(fps):
                rng = np.random.default_rng(int.from_bytes(sha256(f"{formula}/{index}".encode()).digest()[:8], "big"))
                active = np.flatnonzero(reference)
                inactive = np.flatnonzero(reference == 0)
                noisy = np.zeros_like(reference)
                keep = max(1, len(active) // 2)
                noisy[rng.choice(active, keep, replace=False)] = 1
                noisy[rng.choice(inactive, len(active) - keep, replace=False)] = 1
                random_fp = np.zeros_like(reference)
                random_fp[rng.choice(inactive, len(active), replace=False)] = 1
                views = {"exact": reference, "partially_corrupted": noisy,
                         "same_formula_wrong": fps[(index + 1) % size], "random_density_matched": random_fp}
                row = {"formula": formula, "technical_query_index": index, "candidate_tokens": counts.tolist(),
                       "zero_logp": zero.tolist(), "views": {}, "zero_rank": rank_at((zero / counts).tolist(), index)}
                ranks["zero_token_mean"].append(row["zero_rank"])
                for name, view in views.items():
                    conditional, err = teacher_scores(decoder, batch, view)
                    max_loss_error = max(max_loss_error, err)
                    ratio = conditional - zero
                    rank = rank_at((ratio / counts).tolist(), index)
                    ranks[f"{name}_mean_log_ratio"].append(rank)
                    row["views"][name] = {"active_bits": int(view.sum()), "logp": conditional.tolist(),
                                          "mean_log_ratio_rank": rank,
                                          "raw_token_mean_rank": rank_at((conditional / counts).tolist(), index),
                                          "sequence_log_ratio_rank": rank_at(ratio.tolist(), index)}
                cases.append(row)
            print(formula, size, "fixed candidates", flush=True)
    if max_causal_error > 2e-5:
        raise ValueError("Author model logits depend on future candidate tokens")
    report = {"status": "technical_scored", "source_revision": AUTHOR_REVISION, "source_sha256": digest(Path(__file__)),
              "model_sha256": entries[MODEL_PATH]["sha256"], "manifest_sha256": MANIFEST_SHA,
              "parameter_count": sum(p.numel() for p in decoder.parameters()), "spectra_used": False,
              "held_truth_used": False, "competition_submission": False, "rdkit": rdBase.rdkitVersion,
              "torch": torch.__version__, "device": "CPU", "elapsed_seconds": monotonic() - start,
              "max_manual_author_loss_error": max_loss_error, "max_causal_prefix_error": max_causal_error,
              "metrics": {name: {"top1": values.count(1), "mrr": mean(1 / rank for rank in values)}
                          for name, values in ranks.items()},
              "cases": cases}
    (OUTPUT / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)


if __name__ == "__main__":
    if "--experiment" in sys.argv:
        run()
    else:
        install_and_run("--experiment")
