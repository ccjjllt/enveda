"""Compare fixed and learned candidate-side projections on frozen native-ion pairs."""

import argparse
import inspect
import json
import re
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import fsum, isfinite
from pathlib import Path
from random import Random
from time import monotonic


OWNER = "jiyujia"
FIT_SLUG = "enveda-075-native-nonh-projection-fit"
SCORE_SLUG = "enveda-075-native-nonh-projection-score"
FIT_SEAL = "native_objective_nonh_projection_fit_seal.json"
SCORE_SEAL = "native_objective_nonh_projection_score.json"
SCORE_ROWS = "native_objective_nonh_projection_rows.json"
ARMS = ("fixed_candidate_projection", "learned_candidate_projection")
ANCHOR = "frozen_hplus_fingerprint"
PROJECTION = 256
LR = 1e-4
WEIGHT_DECAY = 1e-4
THREADS = 4
BOOTSTRAPS = 2000


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_backbone(inputs, pins):
    model = network()
    model.load_state_dict(parent_state(inputs, pins["parent_ref"], pins["parent_sha256"],
                                       pins["parent_train_sha256"]), strict=True)
    return model.requires_grad_(False).eval()


def frozen_features(backbone, tokens):
    import torch

    ids, intensities, _ = tokens
    head = backbone.head[:-1]
    # no_grad keeps ordinary CPU tensors that the fitted linear layers can save for backward.
    with torch.no_grad():
        return torch.cat([head(backbone.bins(ids[i:i+FIT_BATCH], per_sample_weights=intensities[i:i+FIT_BATCH]))
                          for i in range(0, len(ids), FIT_BATCH)])


def initial_candidate_projection():
    import torch

    generator = torch.Generator().manual_seed(SEED)
    matrix = torch.randn(FINGERPRINT, PROJECTION, generator=generator)
    return torch.linalg.qr(matrix, mode="reduced").Q.T.contiguous()


def projection_model(ions, initial, learn_candidate):
    import torch
    from torch import nn

    # Keep the seeded spectral and ion initialisation identical across the two fit arms.
    torch.manual_seed(SEED)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.spectral = nn.Linear(WIDTH, PROJECTION, bias=False)
            self.ion = nn.Embedding(len(ions) + 1, PROJECTION, padding_idx=0)
            self.candidate = nn.Linear(FINGERPRINT, PROJECTION, bias=False)
            nn.init.zeros_(self.ion.weight)
            if initial is not None:
                with torch.no_grad():
                    self.candidate.weight.copy_(initial)
            self.candidate.requires_grad_(learn_candidate)

        def forward(self, spectra, adducts, deck, fingerprints):
            from torch.nn import functional as F

            queries = F.normalize(self.spectral(spectra) + self.ion(adducts), dim=-1)
            # Project each distinct valid structure once per batch. Padding is masked after the dot product.
            unique, index = torch.unique(deck.clamp_min(0), sorted=True, return_inverse=True)
            keys = F.normalize(self.candidate(fingerprints.index_select(0, unique)), dim=-1)
            values = (queries[:, None, :] * keys[index]).sum(dim=-1)
            return values.masked_fill(deck < 0, -torch.inf)

    return Model()


def tensor_pin(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def fit_arm(rows, features, adducts, fingerprints, molecule_weights, model):
    import torch
    from torch.nn import functional as F

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEED)
    draw = Random(SEED)
    deck_digest = sha256()
    losses = []
    for epoch in range(EPOCHS_NONH):
        errors_this_epoch = []
        for indexes in torch.randperm(len(rows), generator=generator).split(FIT_BATCH):
            deck = candidates([rows[i] for i in indexes.tolist()], "cpu", draw)
            deck_digest.update(indexes.numpy().tobytes())
            deck_digest.update(deck.numpy().tobytes())
            logits = model(features[indexes], adducts[indexes], deck, fingerprints) / TEMPERATURE
            target = torch.zeros(len(indexes), dtype=torch.long)
            weight = molecule_weights[indexes]
            weighted_error = torch.dot(F.cross_entropy(logits, target, reduction="none"), weight)
            optimizer.zero_grad(set_to_none=True)
            (weighted_error / weight.sum()).backward()
            optimizer.step()
            errors_this_epoch.append(float(weighted_error.detach()))
        losses.append(fsum(errors_this_epoch) / float(molecule_weights.sum()))
        print(json.dumps(dict(epoch=epoch + 1, loss=losses[-1]), allow_nan=False), flush=True)
    return losses, deck_digest.hexdigest()


def fit(inputs, out, pins):
    import torch

    started = monotonic()
    torch.set_num_threads(THREADS)
    train, fp, raw = source_data(inputs, pins["train_ref"], pins["train_sha256"], "train")
    parent = train["parent_h_inputs"]["train"]
    if (parent["ref"], parent["seal_sha256"]) != (PARENT_TRAIN, pins["parent_train_sha256"]):
        raise ValueError("The native fit role must be isolated from the exact protonated parent")
    rows = usable(raw)
    counts = Counter(row["molecule_id"] for row in rows)
    if (len(raw), len(rows), len(counts)) != (3855, 3050, 1423):
        raise ValueError("Unexpected sealed native fit population")
    ions = {ion: index for index, ion in enumerate(sorted({row["adduct"] for row in rows}), 1)}
    tokens = measured_tokens(rows, ions, "cpu")
    backbone = frozen_backbone(inputs, pins)
    features = frozen_features(backbone, tokens)
    fingerprints = torch.from_numpy(fp).to(dtype=torch.float32)
    molecule_weights = torch.tensor([1 / counts[row["molecule_id"]] for row in rows])
    initial = initial_candidate_projection()
    initial_pin = tensor_pin(initial)
    outputs, losses, decks, finales, spectral_starts = {}, {}, {}, {}, {}
    out.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        print(json.dumps(dict(arm=arm, projection=PROJECTION)), flush=True)
        model = projection_model(ions, initial, learn_candidate=arm == ARMS[1])
        spectral_starts[arm] = tensor_pin(model.spectral.weight)
        losses[arm], decks[arm] = fit_arm(rows, features, tokens[2], fingerprints, molecule_weights, model)
        finales[arm] = tensor_pin(model.candidate.weight)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        outputs[path.name] = artifact(path)
    if (len(set(decks.values())) != 1 or len(set(spectral_starts.values())) != 1
            or finales[ARMS[0]] != initial_pin or finales[ARMS[1]] == initial_pin):
        raise ValueError("The projection arms did not use a matched, effective intervention")
    report = dict(status="sealed", scope="fit_only", data_ref=pins["train_ref"], data_sha256=pins["train_sha256"],
                  parent_ref=pins["parent_ref"], parent_sha256=pins["parent_sha256"],
                  parent_train_sha256=pins["parent_train_sha256"], backbone_frozen=True, feature="prelogit_256",
                  arms=list(ARMS), projection=PROJECTION, ion_map=ions, epochs=EPOCHS_NONH,
                  candidate_sample_cap=NEGATIVES, temperature=TEMPERATURE, seed=SEED, lr=LR,
                  train_scans=len(rows), train_identities=len(counts), total_fit_role_scans=len(raw),
                  paired_batch_deck_sha256=decks[ARMS[0]], initial_candidate_sha256=initial_pin,
                  initial_spectral_sha256=spectral_starts[ARMS[0]], final_candidate_sha256=finales,
                  fit_loss=losses, outputs=outputs, device="cpu", elapsed_s=monotonic() - started,
                  competition_submission=False)
    (out / FIT_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status="sealed", rows=len(rows), elapsed_s=report["elapsed_s"])), flush=True)


def matched_donors(rows, raw):
    indices, donors = [], []
    fields = ("adduct", "instrument_type", "acquisition_source", "scan_origin")
    for index, row in enumerate(rows):
        donor = raw.get(row["wrong_spectrum_parquet_row"])
        if donor is None:
            continue
        if (donor["molecule_id"] == row["molecule_id"] or any(donor[k] != row[k] for k in fields)
                or energy_key(donor["collision_energy_ev"]) != energy_key(row["collision_energy_ev"])
                or abs(donor["precursor_mz"] - row["precursor_mz"]) > 1e-5 * row["precursor_mz"]):
            raise ValueError("Wrong-spectrum control violates native ion or its measured precursor window")
        indices.append(index)
        donors.append(donor)
    return indices, donors


def deltas(rows, contrast):
    by_identity = defaultdict(list)
    for row in rows:
        if all(field in row for field in contrast):
            rr = [1 / row[field] if row[field] <= 25 else 0. for field in contrast]
            by_identity[row["molecule_id"]].append(fsum(v if i % 2 == 0 else -v for i, v in enumerate(rr)))
    values = [fsum(group) / len(group) for group in by_identity.values()]
    result = dict(scans=sum(map(len, by_identity.values())), identities=len(values), delta_mrr25=None, ci95=None)
    if values:
        size = len(values)
        draw = Random(SEED)
        intervals = sorted(fsum(draw.choices(values, k=size)) / size for _ in range(BOOTSTRAPS))
        trim = int(BOOTSTRAPS * .025)
        result.update(delta_mrr25=fsum(values) / size, ci95=[intervals[trim], intervals[-1 - trim]],
                      identities_improved=sum(x > 0 for x in values), identities_worsened=sum(x < 0 for x in values))
    return result


def contrasts(rows):
    fixed, learned = ARMS

    def pair(view):
        return (learned + "_" + view, fixed + "_" + view)

    return dict(learned_vs_fixed_real=deltas(rows, pair("real")),
                learned_vs_fixed_zero=deltas(rows, pair("zero")),
                learned_vs_fixed_wrong=deltas(rows, pair("wrong")),
                gain_real_minus_zero=deltas(rows, (*pair("real"), *reversed(pair("zero")))),
                gain_real_minus_wrong=deltas(rows, (*pair("real"), *reversed(pair("wrong")))),
                learned_vs_fixed_real_residual=deltas(rows, pair("real_residual")),
                learned_vs_fixed_wrong_residual=deltas(rows, pair("wrong_residual")),
                residual_gain_real_minus_wrong=deltas(rows, (*pair("real_residual"),
                                                             *reversed(pair("wrong_residual")))))


def score_view(backbone, models, tokens, deck, fingerprints):
    import torch

    features = frozen_features(backbone, tokens)
    scores = {name: [] for name in (*ARMS, ANCHOR)}
    with torch.no_grad():
        for i in range(0, len(deck), FIT_BATCH):
            s = slice(i, i + FIT_BATCH)
            for name, model in models.items():
                scores[name].append(model(features[s], tokens[2][s], deck[s], fingerprints))
            scores[ANCHOR].append(cosine(backbone.head[-1](features[s]), deck[s], fingerprints))
    return {name: torch.cat(batches) for name, batches in scores.items()}


def score(inputs, out, pins, fit_pin):
    import torch

    torch.set_num_threads(THREADS)
    fit_ref = f"{OWNER}/{FIT_SLUG}/1"
    path = mounted(inputs, fit_ref, FIT_SEAL)
    if digest(path) != fit_pin:
        raise ValueError("Projection model manifest SHA differs")
    fit_seal = json.loads(path.read_bytes())
    expected = dict(status="sealed", scope="fit_only", data_ref=pins["train_ref"], data_sha256=pins["train_sha256"],
                    parent_ref=pins["parent_ref"], parent_sha256=pins["parent_sha256"],
                    parent_train_sha256=pins["parent_train_sha256"], device="cpu", backbone_frozen=True,
                    arms=list(ARMS), projection=PROJECTION, train_scans=3050, competition_submission=False)
    if any(fit_seal.get(key) != value for key, value in expected.items()):
        raise ValueError("Projection fit custody or arm design differs")
    _, fp, raw = source_data(inputs, pins["validation_ref"], pins["validation_sha256"], "validation")
    rows = usable(raw)
    paired_indices, donors = matched_donors(rows, raw)
    available = sum(row["wrong_spectrum_parquet_row"] is not None for row in raw.values())
    if (len(raw), len(rows), available) != (575, 223, 45) or not donors:
        raise ValueError("Unexpected held native or matched wrong-spectrum population")
    ions = fit_seal["ion_map"]
    initial_pin = fit_seal["initial_candidate_sha256"]
    models = {}
    for arm in ARMS:
        model = projection_model(ions, initial=None, learn_candidate=False)
        name = arm + ".pt"
        model.load_state_dict(torch.load(check_file(path.with_name(name), fit_seal["outputs"][name]),
                                         map_location="cpu", weights_only=True), strict=True)
        pin = tensor_pin(model.candidate.weight)
        if pin != fit_seal["final_candidate_sha256"][arm] or (pin == initial_pin) != (arm == ARMS[0]):
            raise ValueError("Candidate projection does not match the selected fit arm")
        models[arm] = model.eval()
    backbone = frozen_backbone(inputs, pins)
    fingerprints = torch.from_numpy(fp).to(dtype=torch.float32)
    measured = measured_tokens(rows, ions, "cpu")
    zero = (torch.zeros_like(measured[0]), torch.zeros_like(measured[1]), measured[2])
    paired = [rows[i] for i in paired_indices]
    wrong = measured_tokens(donors, ions, "cpu", paired)
    records = [dict(molecule_id=row["molecule_id"], parquet_row=row["parquet_row"], adduct=row["adduct"],
                    instrument=row["instrument_type"], source=row["acquisition_source"], origin=row["scan_origin"],
                    candidate_count=1 + row["negative_pool_size"], adduct_in_fit=row["adduct"] in ions)
               for row in rows]
    deck = candidates(rows, "cpu")
    zero_scores = score_view(backbone, models, zero, deck, fingerprints)
    for name, values in zero_scores.items():
        for record, rank in zip(records, ranks(values, deck), strict=True):
            record[name + "_zero"] = rank
    for title, tokens, indexes in (("real", measured, list(range(len(rows)))), ("wrong", wrong, paired_indices)):
        selected_deck = deck[indexes]
        for name, values in score_view(backbone, models, tokens, selected_deck, fingerprints).items():
            for index, rank in zip(indexes, ranks(values, selected_deck), strict=True):
                records[index][name + "_" + title] = rank
            if name in ARMS:
                residual = (values - zero_scores[name][indexes]).masked_fill(selected_deck < 0, -torch.inf)
                for index, rank in zip(indexes, ranks(residual, selected_deck), strict=True):
                    records[index][name + "_" + title + "_residual"] = rank
    fields = [arm + "_" + title for arm in ARMS for title in ("real", "zero", "wrong", "real_residual", "wrong_residual")]
    fields.extend(ANCHOR + "_" + title for title in ("real", "zero", "wrong"))
    per_adduct = {}
    for ion in sorted({r["adduct"] for r in records}):
        subset = [r for r in records if r["adduct"] == ion]
        per_adduct[ion] = dict(metrics=summarize(subset, fields), contrasts=contrasts(subset))
    out.mkdir(exist_ok=True, parents=True)
    table = out / SCORE_ROWS
    table.write_text(json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n")
    paired_records = [records[i] for i in paired_indices]
    result = dict(status="scored", scope="independent native-ion split; supplied positives and full frozen mass decks",
                  data_ref=pins["validation_ref"], data_sha256=pins["validation_sha256"], fit_ref=fit_ref,
                  fit_sha256=fit_pin, parent_ref=pins["parent_ref"], parent_sha256=pins["parent_sha256"],
                  arms=list(ARMS), anchor=ANCHOR, scans=len(rows), all_role_scans=len(raw), matched_wrong_scans=len(donors),
                  available_wrong_scans=available,
                  pooled=summarize(records, fields), paired=summarize(paired_records, fields),
                  contrasts=contrasts(records), paired_contrasts=contrasts(paired_records), by_adduct=per_adduct,
                  bootstrap_repeats=BOOTSTRAPS, rows=artifact(table), competition_submission=False)
    (out / SCORE_SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status="scored", contrasts=result["contrasts"]), allow_nan=False), flush=True)


def build(out, mode, fit_pin=None):
    import native_candidate_objective_fit as base
    import native_candidate_objective_nonh_pairs as pairs
    import native_objective_nonh_fit as native

    root = Path(__file__).resolve().parents[3]
    evidence = json.loads((root / "data/references/075-native-objective-nonh-2026-11-29.json").read_bytes())
    for module in (native, base, pairs):
        if digest(Path(module.__file__)) != evidence["sources"][module.__name__]["sha256"]:
            raise ValueError(f"The reused native source differs from its seal: {module.__name__}")
    train, validation = (evidence["data"][role] for role in ("train", "validation"))
    parent = evidence["parent"]
    pins = dict(train_ref=train["ref"], train_sha256=train["sha256"], validation_ref=validation["ref"],
                validation_sha256=validation["sha256"], parent_ref=parent["ref"], parent_sha256=parent["sha256"],
                parent_train_sha256=parent["train_sha256"])
    if (train["ref"] != f"{OWNER}/{native.DATA_PREFIX}-train/1"
            or validation["ref"] != f"{OWNER}/{native.DATA_PREFIX}-validation/1"
            or parent["ref"] != native.PARENT_DATASET
            or not all(re.fullmatch("[0-9a-f]{64}", pin) for key, pin in pins.items() if key.endswith("sha256"))):
        raise ValueError("Expected the previously sealed native roles and exact Colab parent dataset")
    runtime = Path(__file__).read_text().split("\ndef build(", 1)[0]
    constants = {key: getattr(base, key) for key in ("PEAKS", "BINS", "BIN_WIDTH", "WIDTH", "FINGERPRINT",
                                                   "SEED", "TEMPERATURE")}
    constants.update({key: getattr(native, key) for key in ("DATA_SEAL", "QUERIES", "STRUCTURES", "PARENT_TRAIN",
                       "PARENT_SEAL", "PARENT_WEIGHT", "EPOCHS_NONH", "NEGATIVES", "FIT_BATCH", "CHANNELS", "ORBITRAP_IONS")})
    for key in ("CHANNELS", "ORBITRAP_IONS"):
        # Deterministic source digests across different builder hash seeds.
        constants[key] = tuple(sorted(constants[key]))
    glue = "\n".join(f"{key} = {value!r}" for key, value in constants.items())
    helpers = [base.mounted, base.check_file, base.binned, base.network, base.cosine, base.ranks, base.artifact,
               native.source_data, native.measured_tokens, native.candidates, native.parent_state, native.usable,
               native.summarize, pairs.energy_key]
    shared = "\n\n".join(inspect.getsource(fn) for fn in helpers)
    args = (pins,)
    if mode == "fit":
        if fit_pin is not None:
            raise ValueError("Fit must not receive a projection checkpoint")
        slug, kernels = FIT_SLUG, [train["ref"]]
    else:
        if not re.fullmatch("[0-9a-f]{64}", fit_pin or ""):
            raise ValueError("Score requires the actual projection fit seal SHA-256")
        args += (fit_pin,)
        slug, kernels = SCORE_SLUG, [validation["ref"], f"{OWNER}/{FIT_SLUG}/1"]
    runtime += f'\n\n{glue}\n\n{shared}\n\n{mode}(Path("/kaggle/input"), Path("/kaggle/working"), *{args!r})\n'
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    datasets = [parent["ref"]]
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=datasets, kernel_sources=kernels, docker_image=base.IMAGE)
    path = out / "kernel-metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(ref=metadata["id"] + "/1", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=digest(path), kernel_sources=kernels, dataset_sources=datasets, pins=pins)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "score"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fit-pin")
    print(json.dumps(build(**vars(cli.parse_args()))))
