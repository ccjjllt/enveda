"""Adapt protonated retrieval weights to native non-protonated spectra."""

import argparse
import inspect
import json
import re
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import fsum, isfinite
from pathlib import Path
from time import monotonic


OWNER = "jiyujia"
DATA_PREFIX = "enveda-075-native-objective-nonh"
FIT_SLUG = DATA_PREFIX + "-fit"
SCORE_SLUG = DATA_PREFIX + "-score"
DATA_SEAL = "native_objective_nonh_pairs_seal.json"
QUERIES = "native_objective_nonh_queries.parquet"
STRUCTURES = "native_objective_nonh_structures.parquet"
FIT_SEAL = "native_objective_nonh_fit_seal.json"
SCORE_SEAL = "native_objective_nonh_score.json"
SCORE_ROWS = "native_objective_nonh_rows.json"
PARENT_KERNEL = "jiyujia/enveda-075-native-retrieval-objective-fit/1"
PARENT_DATASET = "jiyujia/enveda-075-native-contrast-colab-weights/1"
PARENT_TRAIN = "jiyujia/enveda-075-native-candidate-objective-train/2"
PARENT_SEAL = "native_retrieval_objective_fit_seal.json"
PARENT_WEIGHT = "candidate_cosine_ce.pt"
ARMS = ("protonated", "adapt_head", "adapt_all", "nonh_from_scratch")
EPOCHS_NONH = 10
NEGATIVES = 63
FIT_BATCH = 64
CHANNELS = {("enveda-180", "timsTOF"), ("gnps", "Orbitrap"), ("pluskal_ms2", "Orbitrap")}
ORBITRAP_IONS = {"[M-H2O+H]+", "[M-2H2O+H]+"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_data(inputs, ref, pin, role):
    import numpy as np
    import pyarrow.parquet as pq

    path = mounted(inputs, ref, DATA_SEAL)
    if digest(path) != pin:
        raise ValueError("Native non-protonated pair seal differs")
    seal = json.loads(path.read_bytes())
    if (seal["status"] != "sealed" or seal["role"] != role or seal["ppm"] != 10
            or seal["models_trained"] != 0 or seal["competition_submission"] is not False
            or set(seal["outputs"]) != {STRUCTURES, QUERIES}):
        raise ValueError("Expected one independently sealed non-protonated role")
    pool, raw = (pq.read_table(check_file(path.with_name(name), seal["outputs"][name])).to_pylist()
                 for name in (STRUCTURES, QUERIES))
    pool.sort(key=lambda row: row["structure_index"])
    if not pool or any(r["structure_index"] != i or r["split"] != role
                       or not isinstance(r["morgan_r2_1024"], bytes) or len(r["morgan_r2_1024"]) != FINGERPRINT // 8
                       for i, r in enumerate(pool)):
        raise ValueError("The frozen candidate role or 1024-bit fingerprint shape differs")
    fingerprints = np.unpackbits(np.frombuffer(b"".join(r["morgan_r2_1024"] for r in pool), dtype=np.uint8)
                                 .reshape(-1, FINGERPRINT // 8), axis=1, bitorder="little")
    rows = {}
    for row in raw:
        i, offset = row["structure_index"], row["parquet_row"]
        channel = (row["acquisition_source"], row["instrument_type"])
        ion, mz = row["adduct"], row["precursor_mz"]
        negatives = [*row["same_formula_negatives"], *row["mass_only_negatives"]]
        if (not 0 <= i < len(pool) or row["molecule_id"] != pool[i]["molecule_id"]
                or i in negatives or len(negatives) != len(set(negatives))
                or any(not 0 <= n < len(pool) or pool[n]["official_identity"] == pool[i]["official_identity"]
                       for n in negatives)
                or row["split"] != role or offset in rows or channel not in CHANNELS
                or row["scan_origin"] not in {"official", "july"}
                or (row["scan_origin"] == "july" and channel != ("enveda-180", "timsTOF"))
                or (channel[1] == "Orbitrap" and row["adduct"] not in ORBITRAP_IONS)
                or ion not in seal["supported_adducts"] or ion == "[M+H]+" or not isfinite(mz) or mz <= 0
                or row["negative_pool_size"] != len(negatives)):
            raise ValueError("A raw non-protonated scan or its candidate deck has incorrect custody")
        center, tolerance = mz - seal["supported_adducts"][ion], 1e-5 * mz
        if any(abs(pool[j]["neutral_exact_mass_da"] - center) > tolerance + 1e-9 for j in (i, *negatives)):
            raise ValueError("A candidate falls outside the original native-ion window")
        rows[offset] = row
    if len(rows) != seal["rows"] or len(pool) != seal["structures"]:
        raise ValueError("Observed scan and candidate roster counts differ from the role seal")
    return seal, fingerprints, rows


def adaptation(ions):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = network()
            self.adduct_bias = nn.Embedding(len(ions) + 1, FINGERPRINT, padding_idx=0)
            torch.nn.init.zeros_(self.adduct_bias.weight)

        def forward(self, ids, weights, adduct):
            return self.backbone(ids, weights) + self.adduct_bias(adduct)

    return Model()


def measured_tokens(rows, ions, device, donor_targets=None):
    import numpy as np
    import torch

    if donor_targets is None:
        values = [binned(row) for row in rows]
    else:
        values = [binned(row, precursor=target["precursor_mz"])
                  for row, target in zip(rows, donor_targets, strict=True)]
    ids, weights = zip(*values, strict=True)
    mask = [ions.get(row["adduct"], 0) for row in rows]
    return (torch.from_numpy(np.stack(ids)).to(device), torch.from_numpy(np.stack(weights)).to(device),
            torch.tensor(mask, dtype=torch.long, device=device))


def candidates(rows, device, draw=None):
    import numpy as np
    import torch

    lists = []
    for row in rows:
        hard = row["same_formula_negatives"]
        mass = row["mass_only_negatives"]
        if draw is None:
            pool = [*hard, *mass]
        else:
            same = draw.sample(hard, min(len(hard), NEGATIVES // 2))
            chosen = set(same)
            options = [i for i in (*hard, *mass) if i not in chosen]
            pool = same + draw.sample(options, min(len(options), NEGATIVES - len(same)))
        lists.append([row["structure_index"], *pool])
    array = np.full((len(rows), max(map(len, lists))), -1, dtype=np.int64)
    for i, row in enumerate(lists):
        array[i, :len(row)] = row
    return torch.from_numpy(array).to(device)


def parent_state(inputs, ref, pin, train_pin):
    import torch

    path = mounted(inputs, ref, PARENT_SEAL)
    if digest(path) != pin:
        raise ValueError("Protonated parent fit seal SHA differs")
    parent = json.loads(path.read_bytes())
    if (parent["status"] != "sealed" or parent["scope"] != "fit_only" or parent["data_ref"] != PARENT_TRAIN
            or parent["data_seal_sha256"] != train_pin or parent["competition_submission"] is not False
            or "candidate_cosine_ce" not in parent["objectives"]):
        raise ValueError("Expected the split-isolated protonated candidate objective")
    p = check_file(path.with_name(PARENT_WEIGHT), parent["outputs"][PARENT_WEIGHT])
    return torch.load(p, map_location="cpu", weights_only=True)


def usable(raw):
    return [r for r in raw.values() if r["same_formula_negatives"] or r["mass_only_negatives"]]


def fit(inputs, out, ref, pin, parent, parent_pin, train_pin):
    from random import Random
    import torch
    from torch.nn import functional as F

    started = monotonic()
    if not torch.cuda.is_available():
        raise ValueError("Fit must use the configured Kaggle GPU")
    torch.set_num_threads(4)
    seal, fp, raw = source_data(inputs, ref, pin, "train")
    parent_input = seal["parent_h_inputs"]["train"]
    if (parent_input["ref"], parent_input["seal_sha256"]) != (PARENT_TRAIN, train_pin):
        raise ValueError("Adaptation role is not isolated from the exact protonated checkpoint development split")
    rows = usable(raw)
    if not rows:
        raise ValueError("No measured non-protonated training scans have compatible negatives")
    ions = {ion: i for i, ion in enumerate(sorted({row["adduct"] for row in rows}), 1)}
    state = parent_state(inputs, parent, parent_pin, train_pin)
    ids, intensities, ion_ids = measured_tokens(rows, ions, "cuda")
    fp = torch.from_numpy(fp).to(device="cuda", dtype=torch.float32)
    identity_counts = Counter(row["molecule_id"] for row in rows)
    weights = torch.tensor([1 / identity_counts[row["molecule_id"]] for row in rows], device="cuda")
    out.mkdir(exist_ok=True, parents=True)
    metrics, outputs = {}, {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = adaptation(ions)
        if arm != "nonh_from_scratch":
            model.backbone.load_state_dict(state, strict=True)
        if arm != "protonated":
            model.to("cuda")
            model.backbone.bins.requires_grad_(arm != "adapt_head")
            head_lr = 3e-4 if arm == "nonh_from_scratch" else 1e-4
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.head.parameters(), "lr": head_lr},
                {"params": model.adduct_bias.parameters(), "lr": head_lr},
                {"params": model.backbone.bins.parameters(), "lr": head_lr if arm == "nonh_from_scratch" else 3e-5},
            ], weight_decay=1e-4)
            generator = torch.Generator().manual_seed(SEED)
            draw = Random(SEED)
            losses = []
            for epoch in range(EPOCHS_NONH):
                total = 0.
                for index in torch.randperm(len(rows), generator=generator).split(FIT_BATCH):
                    cands = candidates([rows[i] for i in index.tolist()], "cuda", draw)
                    ix = index.to("cuda")
                    score = cosine(model(ids[ix], intensities[ix], ion_ids[ix]), cands, fp) / TEMPERATURE
                    errors = F.cross_entropy(score, torch.zeros(len(ix), device="cuda", dtype=torch.long),
                                             reduction="none")
                    batch_weights = weights[ix]
                    loss = torch.dot(errors, batch_weights)
                    optimizer.zero_grad(set_to_none=True)
                    (loss / batch_weights.sum()).backward()
                    optimizer.step()
                    total += float(loss.detach())
                losses.append(total / len(identity_counts))
                print(json.dumps(dict(arm=arm, epoch=epoch + 1, loss=losses[-1]), allow_nan=False), flush=True)
            metrics[arm] = losses
            del optimizer
        p = out / (arm + ".pt")
        torch.save({k: x.cpu() for k, x in model.state_dict().items()}, p)
        outputs[p.name] = artifact(p)
        del model
    report = dict(status="sealed", scope="fit_only", data_ref=ref, data_sha256=pin,
                  parent_ref=parent, parent_sha256=parent_pin, parent_train_sha256=train_pin,
                  ion_map=ions, arms=list(ARMS), epochs=EPOCHS_NONH, train_scans=len(rows),
                  train_identities=len(identity_counts), total_fit_role_scans=len(raw),
                  train_ion_counts=dict(Counter(row["adduct"] for row in rows)),
                  train_channel_counts=dict(Counter("/".join((r["scan_origin"], r["acquisition_source"],
                                                               r["instrument_type"], r["adduct"])) for r in rows)),
                  scans_in_sampling_pool_gt63=sum(len(r["same_formula_negatives"]) + len(r["mass_only_negatives"]) > NEGATIVES
                                                  for r in rows),
                  fit_loss=metrics, outputs=outputs, gpu=torch.cuda.get_device_name(), elapsed_s=monotonic() - started,
                  competition_submission=False)
    (out / FIT_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def summarize(records, arms):
    result = {}
    for name in arms:
        groups = defaultdict(list)
        for row in records:
            if name in row:
                groups[row["molecule_id"]].append(row[name])
        if groups:
            result[name] = dict(identities=len(groups), scans=sum(map(len, groups.values())),
                                mrr25=fsum(fsum(1 / r for r in group if r <= 25) / len(group)
                                            for group in groups.values()) / len(groups),
                                top1_scans=sum(rank == 1 for group in groups.values() for rank in group))
    return result


def predict_ranks(model, rows, tokens, fp):
    import torch

    result = []
    with torch.inference_mode():
        for start in range(0, len(rows), FIT_BATCH):
            stop = start + FIT_BATCH
            deck = candidates(rows[start:stop], "cpu")
            scores = cosine(model(*(tensor[start:stop] for tensor in tokens)), deck, fp)
            result.extend(ranks(scores, deck))
    return result


def score(inputs, out, ref, pin, fit_ref, fit_pin):
    import torch

    torch.set_num_threads(4)
    path = mounted(inputs, fit_ref, FIT_SEAL)
    if digest(path) != fit_pin:
        raise ValueError("Weight manifest SHA differs")
    sealed = json.loads(path.read_bytes())
    if (sealed["status"] != "sealed" or sealed["scope"] != "fit_only" or sealed["data_ref"] == ref
            or sealed["competition_submission"] is not False or sealed["arms"] != list(ARMS)
            or set(sealed["outputs"]) != {arm + ".pt" for arm in ARMS}):
        raise ValueError("Expected matched non-H adaptation and parent snapshots")
    _, fingerprints, raw = source_data(inputs, ref, pin, "validation")
    rows = usable(raw)
    if not rows:
        raise ValueError("No independently held scans have measured candidate comparisons")
    ions = sealed["ion_map"]
    measured = measured_tokens(rows, ions, "cpu")
    zero = (torch.zeros_like(measured[0]), torch.zeros_like(measured[1]), measured[2])
    fp = torch.from_numpy(fingerprints).to(dtype=torch.float32)
    donor_indices, donors = [], []
    for i, row in enumerate(rows):
        donor = raw.get(row["wrong_spectrum_parquet_row"])
        if donor is None:
            continue
        mz = row["precursor_mz"]
        matched_fields = ("adduct", "instrument_type", "acquisition_source", "scan_origin")
        if (donor["molecule_id"] == row["molecule_id"] or any(donor[k] != row[k] for k in matched_fields)
                or energy_key(donor["collision_energy_ev"]) != energy_key(row["collision_energy_ev"])
                or abs(donor["precursor_mz"] - mz) > 1e-5 * mz):
            raise ValueError("Wrong-spectrum control violates native ion or the measured window")
        donor_indices.append(i)
        donors.append(donor)
    paired = [rows[i] for i in donor_indices]
    records = [dict(molecule_id=r["molecule_id"], parquet_row=r["parquet_row"], adduct=r["adduct"],
                    source=r["acquisition_source"], scan_origin=r["scan_origin"], instrument=r["instrument_type"],
                    candidate_count=1 + len(r["same_formula_negatives"]) + len(r["mass_only_negatives"]),
                    adduct_in_fit=r["adduct"] in ions) for r in rows]
    for arm in ARMS:
        name = arm + ".pt"
        model = adaptation(ions)
        model.load_state_dict(torch.load(check_file(path.with_name(name), sealed["outputs"][name]),
                                         map_location="cpu", weights_only=True), strict=True)
        model.eval()
        if donors:
            wrong = measured_tokens(donors, ions, "cpu", paired)
            for i, rank in zip(donor_indices, predict_ranks(model, paired, wrong, fp), strict=True):
                records[i][arm + "_wrong"] = rank
        for view, tokens in (("real", measured), ("zero", zero)):
            for record, rank in zip(records, predict_ranks(model, rows, tokens, fp), strict=True):
                record[arm + "_" + view] = rank
    fields = [arm + "_" + view for arm in ARMS for view in ("real", "zero", "wrong")]
    by_ion = {ion: summarize([r for r in records if r["adduct"] == ion], fields)
              for ion in sorted({r["adduct"] for r in records})}
    profile_rows = defaultdict(list)
    for row in records:
        profile_rows["/".join((row["scan_origin"], row["source"], row["instrument"], row["adduct"]))].append(row)
    out.mkdir(exist_ok=True, parents=True)
    p = out / SCORE_ROWS
    p.write_text(json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n")
    report = dict(status="scored", scope="Held real native non-H spectra, supplied positives and measured mass-window negatives.",
                  data_ref=ref, data_sha256=pin, fit_ref=fit_ref, fit_sha256=fit_pin, arms=list(ARMS),
                  scans=len(rows), all_role_scans=len(raw), matched_wrong_scans=len(donors),
                  pooled=summarize(records, fields), paired=summarize([records[i] for i in donor_indices], fields),
                  by_adduct=by_ion, by_acquisition={k: summarize(v, fields) for k, v in profile_rows.items()},
                  rows=artifact(p), competition_submission=False)
    (out / SCORE_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def build(out, mode, data_ref, data_pin, weights_ref, weights_pin, parent_train_pin=None):
    import native_candidate_objective_fit as base

    role = "train" if mode == "fit" else "validation"
    if data_ref != f"{OWNER}/{DATA_PREFIX}-{role}/1":
        raise ValueError("Supply the exact non-protonated role artifact")
    accepted = {PARENT_KERNEL, PARENT_DATASET} if mode == "fit" else {f"{OWNER}/{FIT_SLUG}/1"}
    if weights_ref not in accepted or not all(re.fullmatch("[a-f0-9]{64}", p) for p in (data_pin, weights_pin)):
        raise ValueError("Supply exact isolated weights and integrity pins")
    args = (data_ref, data_pin, weights_ref, weights_pin)
    if mode == "fit":
        if not re.fullmatch("[a-f0-9]{64}", parent_train_pin or ""):
            raise ValueError("Bind the protonated parent's original training seal")
        args += (parent_train_pin,)
    else:
        if parent_train_pin is not None:
            raise ValueError("The score role needs only one non-protonated fit carrier")
    constants = ("PEAKS", "BINS", "BIN_WIDTH", "WIDTH", "FINGERPRINT", "SEED", "TEMPERATURE")
    setup = "\n".join(f"{k}={getattr(base, k)!r}" for k in constants)
    shared = "\n\n".join(inspect.getsource(getattr(base, n)) for n in
                         ("mounted", "check_file", "binned", "network", "cosine", "ranks", "artifact"))
    from native_candidate_objective_nonh_pairs import energy_key
    shared += "\n\n" + inspect.getsource(energy_key)
    original = Path(__file__).read_text().split("\ndef build(", 1)[0]
    runtime = f'{original}\n\n{setup}\n\n{shared}\n\n{mode}(Path("/kaggle/input"),Path("/kaggle/working"),*{args!r})\n'
    slug = FIT_SLUG if mode == "fit" else SCORE_SLUG
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    datasets = [weights_ref] if weights_ref == PARENT_DATASET else []
    kernels = [data_ref] if datasets else [data_ref, weights_ref]
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=mode == "fit", enable_internet=False, competition_sources=[],
                    dataset_sources=datasets, kernel_sources=kernels, docker_image=base.IMAGE)
    if mode == "fit":
        metadata["machine_shape"] = "NvidiaTeslaT4"
    path = out / "kernel-metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(ref=metadata["id"] + "/1", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=digest(path), kernel_sources=kernels, dataset_sources=datasets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "score"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--data-ref", required=True)
    cli.add_argument("--data-pin", required=True)
    cli.add_argument("--weights-ref", required=True)
    cli.add_argument("--weights-pin", required=True)
    cli.add_argument("--parent-train-pin")
    print(json.dumps(build(**vars(cli.parse_args()))))
