"""Compare binary Morgan with a composite count descriptor on sealed native-ion retrieval."""

import argparse
import inspect
import json
import re
from hashlib import sha256
from pathlib import Path
from runpy import run_path

import los_full_fingerprint_rerank as control
import los_pubchem_full_source_fingerprint as full
import native_candidate_objective_fit as objective
import native_candidate_objective_nonh_pairs as data
import native_objective_e18057_real_slate as wide
import native_objective_nonh_fit as nonh
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
SLUG = "enveda-075-native-sccf"
FIT_SEAL = "native_sccf_fit.json"
SCORE_SEAL = "native_sccf_held_grade.json"
SCORE_ROWS = "native_sccf_held_ranks.json"
NEURAL_SEAL = "native_sccf_e18057_predictions_seal.json"
NEURAL_PREDICTIONS = "native_sccf_e18057_predictions.json"
NEURAL_RESULT = "native_sccf_e18057_grade.json"
NEURAL_ROWS = "native_sccf_e18057_ranks.csv"
FIT_ARMS = ("binary_morgan", "composite")
FIT_OWNERS = ("jiyujia", "ccjjllt", "qingyu1232", "zhuating")
PRIVATE_FIT_COPY = "jiyujia/enveda-075-native-sccf-qingyu-weights/1"
TARGET_WIDTH = 6311
COUNT_WIDTH = 2048
FULL_LIMIT = 400
FEATURE_BATCH = 192
POLICY = (
    "Freeze the official scaffold- and identity-isolated nonprotonated train and held roles. Fit from scratch "
    "with identical weighted fragment/loss EmbeddingBag encoder, adduct input, candidate cosine CE, batches, "
    "negative draws and optimizer per arm. Compare original binary Morgan-r2-1024 with the 6311D composite of "
    "Morgan-r2, atom-pair and explicit-H path counts, plus MACCS. Counts use log1p and each block is L2 normalized. "
    "Use the task's stereo-free molecule identity and the same measured/wrong/zero views. Transfer both matched "
    "arms to the exact uncapped E18057 strict PubChem universe and four native mass/formula routes. Truth is "
    "separately attached for grade. Frozen C34 remains its archived top100; the new arms share a top400 budget."
)


def composite_fingerprints(molecules):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator, GetMorganGenerator, GetRDKitFPGenerator

    morgan = GetMorganGenerator(radius=2, fpSize=COUNT_WIDTH)
    atom_pair = GetAtomPairGenerator(fpSize=COUNT_WIDTH, includeChirality=False)
    paths = GetRDKitFPGenerator(minPath=1, maxPath=7, useHs=True, fpSize=COUNT_WIDTH)
    result = np.zeros((len(molecules), TARGET_WIDTH), dtype=np.float32)
    for i, mol in enumerate(molecules):
        if mol is None:
            continue
        counts = [morgan.GetCountFingerprintAsNumPy(mol), atom_pair.GetCountFingerprintAsNumPy(mol),
                  paths.GetCountFingerprintAsNumPy(Chem.AddHs(mol))]
        features = [np.log1p(x.astype(np.float32)) for x in counts]
        features.append(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32))
        if [x.size for x in features] != [COUNT_WIDTH] * 3 + [167]:
            raise ValueError("Unexpected structural descriptor dimensions")
        result[i] = np.concatenate([x / max(float(np.linalg.norm(x)), 1e-12) for x in features])
    return result


def feature_bank(pool, bits):
    import numpy as np
    from rdkit import Chem

    mols = [Chem.MolFromSmiles(row["smiles"]) for row in pool]
    if any(mol is None for mol in mols):
        raise ValueError("A sealed candidate no longer parses")
    for mol in mols:
        Chem.RemoveStereochemistry(mol)
    modes = dict(binary_morgan=bits.astype(np.float32), composite=composite_fingerprints(mols))
    if any(not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0) for values in modes.values()):
        raise ValueError("One sealed structure has a missing, empty or nonfinite feature row")
    return modes


def retrieval_model(ions, arm):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.bins = nn.EmbeddingBag(1 + 2 * BINS, WIDTH, mode="sum", padding_idx=0)
            self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                      nn.Dropout(0.10), nn.Linear(WIDTH, TARGET_WIDTH))
            self.adduct = nn.Embedding(len(ions) + 1, TARGET_WIDTH, padding_idx=0)
            nn.init.zeros_(self.adduct.weight)

        def forward(self, ids, weights, adduct):
            logits = self.head(self.bins(ids, per_sample_weights=weights)) + self.adduct(adduct)
            return logits[:, :FINGERPRINT] if arm == "binary_morgan" else logits

    return Model()


def fit(out, pins):
    from random import Random
    import torch
    from torch.nn import functional as F

    data_ref, data_pin = pins["train_ref"], pins["train_pin"]
    if not torch.cuda.is_available():
        raise ValueError("Matched composite training needs a Kaggle GPU")
    if any(inputs.rglob("labels.parquet")):
        raise ValueError("Fit must only mount the training role")
    torch.set_num_threads(4)
    proof, pool, bits, raw = source_data(inputs, data_ref, data_pin, "train")
    if proof["external_exclusion"]["e18057"] != pins["external_exclusion"]:
        raise ValueError("E18057 identity, alias and scaffold exclusion changed before training")
    rows = usable(raw)
    if not rows:
        raise ValueError("No fit spectra with native candidate comparisons")
    ions = {ion: i for i, ion in enumerate(sorted({r["adduct"] for r in rows}), 1)}
    tokens = measured_tokens(rows, ions, "cuda")
    counts = Counter(r["molecule_id"] for r in rows)
    weights = torch.tensor([1 / counts[r["molecule_id"]] for r in rows], device="cuda")
    deck = feature_bank(pool, bits)
    losses, files = {}, {}
    for arm in FIT_ARMS:
        torch.manual_seed(SEED)
        batches = torch.Generator().manual_seed(SEED)
        draw = Random(SEED)
        model = retrieval_model(ions, arm).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        fp = torch.from_numpy(deck[arm]).to("cuda")
        values = []
        for epoch in range(EPOCHS_NONH):
            total = 0.
            for index in torch.randperm(len(rows), generator=batches).split(FIT_BATCH):
                ix = index.to("cuda")
                ids = candidates([rows[i] for i in index.tolist()], "cuda", draw)
                logits = cosine(model(*(x[ix] for x in tokens)), ids, fp) / TEMPERATURE
                errors = F.cross_entropy(logits, torch.zeros_like(ix), reduction="none")
                loss = torch.dot(errors, weights[ix])
                optimizer.zero_grad(set_to_none=True)
                (loss / weights[ix].sum()).backward()
                optimizer.step()
                total += float(loss.detach())
            values.append(total / len(counts))
            print(json.dumps(dict(arm=arm, epoch=epoch + 1, loss=values[-1]), allow_nan=False), flush=True)
        losses[arm] = values
        path = out / f"{arm}.pt"
        torch.save({name: value.cpu() for name, value in model.state_dict().items()}, path)
        files[path.name] = artifact(path)
        del model, optimizer, fp
    emit(out / FIT_SEAL, dict(status="sealed", scope="fit_only", policy=POLICY, data_ref=data_ref,
                             data_sha256=data_pin, external_exclusion=pins["external_exclusion"],
                             ion_map=ions, arms=list(FIT_ARMS), epochs=EPOCHS_NONH, seed=SEED,
                             train_scans=len(rows), train_identities=len(counts),
                             train_deck_rows=len(pool), losses=losses, outputs=files,
                             competition_submission=False, gpu=torch.cuda.get_device_name()))


def model_specs(pins):
    import torch

    path = mounted(pins["fit_ref"].split("/")[1], FIT_SEAL)
    record = checked(path, pins["fit_pin"])
    if (record["status"] != "sealed" or record["scope"] != "fit_only" or record["policy"] != POLICY
            or record["data_ref"] != pins["train_ref"] or record["data_sha256"] != pins["train_pin"]
            or record["external_exclusion"] != pins["external_exclusion"]
            or record["arms"] != list(FIT_ARMS) or record["competition_submission"] is not False
            or set(record["outputs"]) != {f"{arm}.pt" for arm in FIT_ARMS}):
        raise ValueError("Wrong matched native training receipt")
    ions = record["ion_map"]
    models = []
    for arm in FIT_ARMS:
        name = f"{arm}.pt"
        model = retrieval_model(ions, arm)
        model.load_state_dict(torch.load(check_file(path.with_name(name), record["outputs"][name]),
                                         map_location="cpu", weights_only=True), strict=True)
        models.append((arm, model.eval(), ions))
    return models


def held(out, pins):
    import torch

    torch.set_num_threads(4)
    proof, pool, bits, raw = source_data(inputs, pins["held_ref"], pins["held_pin"], "validation")
    if proof["external_exclusion"]["e18057"] != pins["external_exclusion"]:
        raise ValueError("Independent held role does not preserve the pre-fit E18057 exclusion")
    features = feature_bank(pool, bits)
    rows = usable(raw)
    records = [dict(molecule_id=r["molecule_id"], adduct=r["adduct"], source=r["acquisition_source"],
                    scan=r["parquet_row"], width=1 + len(r["same_formula_negatives"]) + len(r["mass_only_negatives"]))
               for r in rows]
    pairs = []
    for i, row in enumerate(rows):
        donor = raw.get(row["wrong_spectrum_parquet_row"])
        if donor is None:
            continue
        energy = energy_key(row["collision_energy_ev"])
        if not energy:
            continue
        if (donor["molecule_id"] == row["molecule_id"]
                or energy != energy_key(donor["collision_energy_ev"])
                or any(donor[k] != row[k] for k in ("adduct", "acquisition_source", "instrument_type", "scan_origin"))
                or abs(donor["precursor_mz"] - row["precursor_mz"]) > 1e-5 * row["precursor_mz"]):
            raise ValueError("The paired wrong spectrum differs in acquisition or native precursor")
        pairs.append((i, donor))
    models = model_specs(pins)
    paired = [rows[i] for i, _ in pairs]
    for arm, model, ions in models:
        fp = torch.from_numpy(features[arm])
        measured = measured_tokens(rows, ions, "cpu")
        zero = (torch.zeros_like(measured[0]), torch.zeros_like(measured[1]), measured[2])
        for view, tokens in (("real", measured), ("zero", zero)):
            for record, rank in zip(records, predict_ranks(model, rows, tokens, fp), strict=True):
                record[f"{arm}_{view}"] = rank
        if pairs:
            wrong = measured_tokens([donor for _, donor in pairs], ions, "cpu", paired)
            for (i, _), rank in zip(pairs, predict_ranks(model, paired, wrong, fp), strict=True):
                records[i][f"{arm}_wrong"] = rank
    fields = [f"{arm}_{view}" for arm in FIT_ARMS for view in ("real", "zero", "wrong")]
    pin = emit(out / SCORE_ROWS, records)
    emit(out / SCORE_SEAL, dict(status="scored", scope="frozen measured validation decks", policy=POLICY,
                               pins=pins, cases=len({r["molecule_id"] for r in rows}), scans=len(rows),
                               paired_scans=len(pairs), all=summarize(records, fields),
                               paired=summarize([records[i] for i, _ in pairs], fields),
                               by_adduct={ion: summarize([r for r in records if r["adduct"] == ion], fields)
                                          for ion in sorted({r["adduct"] for r in records})},
                               rows_sha256=pin, competition_submission=False))


def replace_once(method, needle, replacement):
    source = inspect.getsource(method)
    if source.count(needle) != 1:
        raise ValueError(f"The frozen helper changed: {method.__name__}")
    return source.replace(needle, replacement)


def build(stage, out, fit_pin=None, predict_pin=None, fit_owner=nonh.OWNER,
          run_owner=None, private_fit_copy=False, prediction_version=1):
    stage_owner = fit_owner if stage == "fit" else (run_owner or nonh.OWNER)
    if fit_owner not in FIT_OWNERS or stage_owner not in FIT_OWNERS:
        raise ValueError("The fit must use an authorized competition team account")
    if private_fit_copy and (stage != "predict" or stage_owner != "jiyujia" or fit_owner != "qingyu1232"):
        raise ValueError("The private weights copy is reserved for the exact full-pool transfer")
    if prediction_version not in (1, 2) or stage not in ("predict", "grade") and prediction_version != 1:
        raise ValueError("Prediction versions apply to full-pool inference and its detached score")
    pin_ok = lambda item: bool(re.fullmatch("[0-9a-f]{64}", item or ""))
    nonh_data = json.loads((REFERENCES / "075-native-objective-nonh-2026-11-29.json").read_bytes())["data"]
    train, hold = (nonh_data[key] for key in ("train", "validation"))
    exclusion = train["seal"]["external_exclusion"]["e18057"]
    if (not exclusion["official_raw_and_core"] or exclusion["cases"] != 57
            or exclusion != hold["seal"]["external_exclusion"]["e18057"]):
        raise ValueError("Expected exact E18057 split isolation in both measured archives")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    symbols = {k: globals()[k] for k in ("FIT_ARMS", "TARGET_WIDTH", "COUNT_WIDTH", "POLICY", "FIT_SEAL",
                                          "SCORE_SEAL", "SCORE_ROWS", "FULL_LIMIT", "FEATURE_BATCH", "NEURAL_SEAL",
                                          "NEURAL_PREDICTIONS", "NEURAL_RESULT", "NEURAL_ROWS")}
    symbols.update({k: getattr(objective, k) for k in ("PEAKS", "BINS", "BIN_WIDTH", "WIDTH", "FINGERPRINT",
                                                      "TEMPERATURE", "SEED")})
    symbols.update({k: getattr(nonh, k) for k in ("DATA_SEAL", "STRUCTURES", "QUERIES", "CHANNELS",
                                                 "ORBITRAP_IONS", "EPOCHS_NONH", "FIT_BATCH", "NEGATIVES")})
    symbols.update({k: getattr(wide, k) for k in ("PAIR_DA", "RRF_OFFSET", "STRICT_COUNT", "STRICT_DISTINCT", "WIDE_MODES")})
    symbols.update({k: getattr(control, k) for k in ("CASES", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY",
                                                     "BIT_PIN", "N_BITS", "SEAL", "E180_PINS", "PROPOSAL_FILE",
                                                     "PROPOSAL_SEAL", "ARMS", "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE")})
    pinned = dict(train_ref=train["ref"], train_pin=train["sha256"], external_exclusion=exclusion)
    methods = []
    extras = []
    suffix = {"fit": "-fit", "held": "-held", "predict": "-e18057", "grade": "-e18057-score"}[stage]
    slug = SLUG + suffix
    deps = []
    outputs = None
    if stage in {"fit", "held", "predict"}:
        methods += [objective.check_file, objective.binned, retrieval_model]
    if stage in {"fit", "held"}:
        methods += [objective.cosine, nonh.measured_tokens, nonh.candidates, nonh.usable,
                    composite_fingerprints, feature_bank]
        extras.append(replace_once(nonh.source_data, "return seal, fingerprints, rows",
                                   "return seal, pool, fingerprints, rows"))
        # Source-data helpers take a root and a full ref. The replay helpers below use a slug alone.
        extras.append(inspect.getsource(objective.mounted).replace("def mounted(", "def mounted_role("))
        extras[-2] = extras[-2].replace("mounted(inputs, ref, DATA_SEAL)", "mounted_role(inputs, ref, DATA_SEAL)")
        deps = [common["WHEEL"] + "/1"]
    if stage == "fit":
        if fit_pin or predict_pin:
            raise ValueError("Fit accepts no validation or prediction inputs")
        mounts, outputs = [train["ref"]], [FIT_SEAL, *[f"{a}.pt" for a in FIT_ARMS]]
        methods += [objective.artifact, fit]
    elif stage == "held":
        if not pin_ok(fit_pin) or predict_pin:
            raise ValueError("Held grade needs the exact preliminary fit seal")
        pinned.update(fit_ref=f"{fit_owner}/{SLUG}-fit/1", fit_pin=fit_pin,
                      held_ref=hold["ref"], held_pin=hold["sha256"])
        mounts, outputs = [pinned["fit_ref"], hold["ref"]], [SCORE_SEAL, SCORE_ROWS]
        methods += [data.energy_key, objective.ranks, nonh.predict_ranks, nonh.summarize, model_specs, held]
    elif stage == "predict":
        if not pin_ok(fit_pin) or predict_pin:
            raise ValueError("External blind ranking needs only the immutable fit")
        ref = json.loads((REFERENCES / "075-e18057-pubchem-full-source-fingerprint-2026-11-29.json").read_bytes())
        original = ref["prediction"]
        if ref["status"] != "SCORED":
            raise ValueError("The exact independent full C34 comparison is required")
        fit_ref = PRIVATE_FIT_COPY if private_fit_copy else f"{fit_owner}/{SLUG}-fit/1"
        pinned.update(original["inputs"], blind_ref=wide.BLIND, c34_all_ref=ref["predict_ref"],
                      c34_all_seal=ref["prediction_pin"], strict_bytes=original["source_file_sha256"],
                      fit_ref=fit_ref, fit_pin=fit_pin)
        mounts = [pinned[k] for k in ("strict_ref", "cache_ref", "proposal_ref", "blind_ref", "c34_all_ref")]
        if not private_fit_copy:
            mounts.append(fit_ref)
        mounts.append(control.C34)
        deps = [common["WHEEL"] + "/1"]
        if private_fit_copy:
            deps.append(fit_ref)
        outputs = [NEURAL_SEAL, NEURAL_PREDICTIONS]
        symbols.update({key: getattr(full, key) for key in ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER",
                                                          "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
        symbols.update(CONTROL_SEAL=full.PREDICTION_SEAL, CONTROL_PREDICTIONS=full.PREDICTIONS,
                       SHIFTS=run_path(str(HERE / "e180_precursor_transfer.py"))["SHIFTS"])
        methods += [full.DigestReader, control.frozen_inputs, control.original_stock, full.read_candidates,
                    data.energy_key, wide.bind_blind, wide.neural_vectors, model_specs, composite_fingerprints,
                    wide.mono_mass, wide.top_unique, wide.blend]
        encode = replace_once(wide.encode_batch, "output, fingerprints = [], []",
                              "output, fingerprints, canonical = [], [], []")
        encode = encode.replace("key = Chem.MolToInchiKey(normalized)[:14]",
                                "canonical.append(normalized)\n        key = Chem.MolToInchiKey(normalized)[:14]")
        encode = encode.replace("return output, np.stack(fingerprints)",
                                "comp = composite_fingerprints(canonical)\n"
                                "    comp /= np.maximum(np.linalg.norm(comp, axis=1, keepdims=True), 1e-12)\n"
                                "    return output, dict(binary_morgan=np.stack(fingerprints), composite=comp)")
        search = replace_once(wide.rank_windows, "            matrix = np.stack([vectors[k] for k in index])",
                              "            groups = {arm: [i for i,k in enumerate(index) if k[1] == arm] for arm in FIT_ARMS}\n"
                              "            matrix = {arm: np.stack([vectors[index[i]] for i in rows])\n"
                              "                      for arm, rows in groups.items() if rows}")
        search = search.replace("                    scores = matrix @ fingerprint.T",
                                "                    scores = np.zeros((len(index), len(records)), dtype=np.float32)\n"
                                "                    for arm, block in matrix.items():\n"
                                "                        scores[groups[arm]] = block @ fingerprint[arm].T")
        extras += [encode, search]
        methods += [wide.predict]
    else:
        if not pin_ok(predict_pin) or fit_pin:
            raise ValueError("Final scoring accepts only the blind prediction and independent labels")
        labels = json.loads((REFERENCES / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
        if (labels["selection"], labels["labels_sha256"]) != (exclusion["ref"], exclusion["sha256"]):
            raise ValueError("The separate grade labels must match the fit exclusion roster")
        pinned = dict(predict_ref=f"{stage_owner}/{SLUG}-e18057/{prediction_version}", predict_seal=predict_pin,
                      labels_ref=labels["selection"], labels_sha256=labels["labels_sha256"])
        mounts, outputs = [pinned["predict_ref"], pinned["labels_ref"]], [NEURAL_RESULT, NEURAL_ROWS]
        deps = [common["WHEEL"] + "/1"]
        methods += [control.first_rank, control.conservative, wide.blend, wide.grade]
        extras.append(replace_once(wide.metrics, "(1, 5, 25, 100)", "(1, 5, 25, 100, 400)"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    runtime = "\n\n".join((
        "import io,json,os,re,sys,subprocess\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n"
        "from hashlib import file_digest,sha256\nfrom math import fsum,isfinite\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in symbols.items()), helpers, identity,
        *(inspect.getsource(method) for method in methods), *extras, f"{stage}(out, {pinned!r})",
    )) + "\n"
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{stage_owner}/{slug}", title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=stage == "fit", enable_internet=False,
                    docker_image=common["IMAGE"], kernel_sources=mounts, competition_sources=[], dataset_sources=deps)
    if stage == "fit":
        metadata["machine_shape"] = "NvidiaTeslaT4"
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(raw)
    version = prediction_version if stage == "predict" else 1
    return dict(ref=f"{metadata['id']}/{version}", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), kernel_sources=mounts, dataset_sources=deps,
                outputs=outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "held", "predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fit-pin")
    parser.add_argument("--predict-pin")
    parser.add_argument("--fit-owner", choices=FIT_OWNERS, default=nonh.OWNER)
    parser.add_argument("--run-owner", choices=FIT_OWNERS)
    parser.add_argument("--private-fit-copy", action="store_true")
    parser.add_argument("--prediction-version", choices=(1, 2), type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args()))))
