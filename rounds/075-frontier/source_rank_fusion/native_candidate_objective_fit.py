"""Compare fingerprint supervision with candidate-aware ranking on measured Enveda spectra."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from time import monotonic


OWNER = "jiyujia"
DATA_PREFIX = "enveda-075-native-candidate-objective"
FIT_SLUG = "enveda-075-native-retrieval-objective-fit"
GRADE_SLUG = "enveda-075-native-retrieval-objective-score"
DATA_SEAL = "candidate_objective_native_pairs_seal.json"
STRUCTURES = "candidate_objective_native_structures.parquet"
QUERIES = "candidate_objective_native_queries.parquet"
FIT_SEAL = "native_retrieval_objective_fit_seal.json"
GRADE_SEAL = "native_retrieval_objective_score.json"
GRADE_ROWS = "native_retrieval_objective_score_rows.json"
OBJECTIVES = ("fingerprint_bce", "candidate_cosine_ce")
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
PEAKS = 128
BINS = 16000
BIN_WIDTH = 0.1
WIDTH = 256
FINGERPRINT = 1024
BATCH = 128
EPOCHS = 12
SEED = 27191
TEMPERATURE = 0.07


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def mounted(inputs, ref, name):
    slug = ref.split("/")[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    return path


def check_file(path, record):
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Input bytes differ for {path.name}")
    return path


def load_data(inputs, ref, pin, role):
    import numpy as np
    import pyarrow.parquet as pq

    path = mounted(inputs, ref, DATA_SEAL)
    if digest(path) != pin:
        raise ValueError("Measured candidate dataset manifest differs")
    seal = json.loads(path.read_bytes())
    if seal["status"] != "sealed" or seal["role"] != role or set(seal["outputs"]) != {STRUCTURES, QUERIES}:
        raise ValueError("Expected one separately sealed candidate training or validation role")
    files = {name: check_file(path.with_name(name), seal["outputs"][name]) for name in (STRUCTURES, QUERIES)}
    structures = pq.read_table(files[STRUCTURES], columns=["structure_index", "split", "molecule_id", "morgan_r2_1024"])
    structures = sorted(structures.to_pylist(), key=lambda r: r["structure_index"])
    if not structures or any(r["structure_index"] != i or r["split"] != role
                             or len(r["morgan_r2_1024"]) != FINGERPRINT // 8 for i, r in enumerate(structures)):
        raise ValueError("Mixed roles, noncontiguous candidate IDs or invalid fingerprints")
    fingerprints = np.unpackbits(np.frombuffer(b"".join(r["morgan_r2_1024"] for r in structures), dtype=np.uint8)
                                 .reshape(-1, FINGERPRINT // 8), axis=1, bitorder="little")
    queries = pq.read_table(files[QUERIES]).to_pylist()
    rows = {}
    for r in queries:
        i = r["structure_index"]
        negatives = [*r["same_formula_negatives"], *r["mass_only_negatives"]]
        scan = r["parquet_row"]
        if (r["split"] != role or not 0 <= i < len(structures) or structures[i]["molecule_id"] != r["molecule_id"]
                or i in negatives or len(negatives) != len(set(negatives)) or len(negatives) > 64
                or any(not 0 <= n < len(structures) for n in negatives) or scan in rows
                or r["adduct"] != "[M+H]+" or r["instrument_type"] != "timsTOF"):
            raise ValueError("Candidate identities and measured spectrum role differ")
        rows[scan] = r
    return seal, fingerprints, rows


def binned(query, precursor=None):
    import numpy as np

    mz = np.asarray(query["ms2_mzs"], dtype=np.float64)
    intensity = np.asarray(query["ms2_normalized_intensities"], dtype=np.float64)
    parent = float(query["precursor_mz"] if precursor is None else precursor)
    if mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(parent) or parent <= 0:
        raise ValueError("Malformed measured mass spectrum")
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[good], intensity[good]
    if len(mz) < 4:
        raise ValueError("A selected measured scan has fewer than four valid peaks")
    top = np.lexsort((mz, -intensity))[:PEAKS]
    mz, intensity = mz[top], np.sqrt(intensity[top])
    ids = np.zeros(2 * PEAKS, dtype=np.int32)
    weights = np.zeros(2 * PEAKS, dtype=np.float32)
    for view, mass in enumerate((mz, parent - mz)):
        keep = (mass >= 0) & (mass < BINS * BIN_WIDTH)
        bins = np.floor(mass[keep] / BIN_WIDTH).astype(np.int32)
        start = view * PEAKS
        ids[start:start + len(bins)] = 1 + view * BINS + bins
        part = intensity[keep]
        weights[start:start + len(bins)] = part / part.sum() if len(part) else part
    return ids, weights


def tensorize(rows, fingerprints, device):
    import numpy as np
    import torch

    usable = [r for r in rows.values() if r["same_formula_negatives"] or r["mass_only_negatives"]]
    if not usable:
        raise ValueError("No measured queries have a nontrivial mass-matched candidate set")
    ids, weights = zip(*(binned(r) for r in usable), strict=True)
    all_candidates = np.full((len(usable), 65), -1, dtype=np.int64)
    for i, r in enumerate(usable):
        candidates = [r["structure_index"], *r["same_formula_negatives"], *r["mass_only_negatives"]]
        all_candidates[i, :len(candidates)] = candidates
    return (usable, torch.from_numpy(np.stack(ids)).to(device), torch.from_numpy(np.stack(weights)).to(device),
            torch.from_numpy(all_candidates).to(device), torch.from_numpy(fingerprints).to(device=device, dtype=torch.float32))


def network():
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.bins = nn.EmbeddingBag(1 + 2 * BINS, WIDTH, mode="sum", padding_idx=0)
            self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                      nn.Dropout(0.10), nn.Linear(WIDTH, FINGERPRINT))

        def forward(self, ids, weights):
            return self.head(self.bins(ids, per_sample_weights=weights))

    return Model()


def cosine(logits, candidates, fingerprints):
    import torch
    from torch.nn import functional as F

    feature = F.normalize(logits.sigmoid(), dim=1)
    keys = F.normalize(fingerprints[candidates.clamp_min(0)], dim=2)
    return torch.einsum("nd,nkd->nk", feature, keys).masked_fill(candidates < 0, -torch.inf)


def artifact(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def fit(inputs, out, ref, pin):
    from collections import Counter
    import torch
    from torch.nn import functional as F

    started = monotonic()
    if not torch.cuda.is_available():
        raise ValueError("Fit must run in the configured Kaggle GPU session")
    torch.set_num_threads(4)
    _, fingerprints, rows = load_data(inputs, ref, pin, "train")
    usable, ids, weights, candidates, fps = tensorize(rows, fingerprints, "cuda")
    counts = Counter(r["molecule_id"] for r in usable)
    equal_identity = torch.tensor([1.0 / counts[r["molecule_id"]] for r in usable], device="cuda")
    losses, outputs = {}, {}
    out.mkdir(exist_ok=True, parents=True)
    for objective in OBJECTIVES:
        torch.manual_seed(SEED)
        order_rng = torch.Generator().manual_seed(SEED)
        model = network().to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        values = []
        for epoch in range(EPOCHS):
            total = torch.zeros((), device="cuda")
            order = torch.randperm(len(usable), generator=order_rng)
            for index in order.split(BATCH):
                rows_gpu = index.to("cuda")
                cands = candidates[rows_gpu]
                logits = model(ids[rows_gpu], weights[rows_gpu])
                if objective == "fingerprint_bce":
                    errors = F.binary_cross_entropy_with_logits(logits, fps[cands[:, 0]], reduction="none").mean(dim=1)
                else:
                    energies = cosine(logits, cands, fps) / TEMPERATURE
                    errors = F.cross_entropy(energies, torch.zeros(len(index), dtype=torch.long, device="cuda"),
                                             reduction="none")
                loss = torch.dot(errors, equal_identity[rows_gpu])
                optimizer.zero_grad(set_to_none=True)
                (loss / equal_identity[rows_gpu].sum()).backward()
                optimizer.step()
                total += loss.detach()
            value = float((total / len(counts)).item())
            if not -float("inf") < value < float("inf"):
                raise ValueError(f"Nonfinite training loss for {objective}")
            values.append(value)
            print(json.dumps(dict(objective=objective, epoch=epoch + 1, loss=value)), flush=True)
        losses[objective] = values
        path = out / f"{objective}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
        outputs[path.name] = artifact(path)
        del model, optimizer
    report = dict(status="sealed", scope="fit_only", data_ref=ref, data_seal_sha256=pin, train_queries=len(usable),
                  train_identities=len(counts), skipped_no_negative=len(rows) - len(usable),
                  epochs=EPOCHS, seed=SEED, objectives=list(OBJECTIVES), objective_losses=losses, outputs=outputs,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0), competition_submission=False,
                  elapsed_seconds=monotonic() - started)
    (out / FIT_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def ranks(scores, candidates):
    truth = scores[:, :1]
    superior = ((scores > truth) | ((scores == truth) & (candidates < candidates[:, :1]))) & (candidates >= 0)
    return (1 + superior.sum(dim=1)).tolist()


def score(inputs, out, data_ref, data_pin, fit_ref, fit_pin):
    from collections import defaultdict
    from math import fsum
    import numpy as np
    import torch

    torch.set_num_threads(4)
    path = mounted(inputs, fit_ref, FIT_SEAL)
    if digest(path) != fit_pin:
        raise ValueError("Reviewed fit checksum differs")
    manifest = json.loads(path.read_bytes())
    if (manifest["status"] != "sealed" or manifest["scope"] != "fit_only" or manifest["objectives"] != list(OBJECTIVES)
            or manifest["data_ref"] == data_ref or manifest["competition_submission"] is not False
            or set(manifest["outputs"]) != {f"{o}.pt" for o in OBJECTIVES}):
        raise ValueError("Incorrect matched fingerprint and candidate supervised weights")
    _, fingerprints, source = load_data(inputs, data_ref, data_pin, "validation")
    usable, ids, weights, candidates, fps = tensorize(source, fingerprints, "cpu")
    donors, pack = [], []
    for i, target in enumerate(usable):
        donor = source.get(target["wrong_spectrum_parquet_row"])
        if donor is None:
            continue
        parent = target["precursor_mz"]
        if donor["molecule_id"] == target["molecule_id"] or abs(donor["precursor_mz"] - parent) > parent * 1.0e-5:
            raise ValueError("The wrong-spectrum control fails the independent precursor window")
        donors.append(i)
        pack.append(binned(donor, precursor=parent))
    if pack:
        wi, ww = zip(*pack, strict=True)
        wrong = (torch.from_numpy(np.stack(wi)), torch.from_numpy(np.stack(ww)))
    else:
        wrong = (ids[:0], weights[:0])
    donor_indices = set(donors)
    records = [dict(molecule_id=r["molecule_id"], parquet_row=r["parquet_row"],
                    matched_wrong=r["wrong_spectrum_parquet_row"] if i in donor_indices else None,
                    candidate_count=int((candidates[i] >= 0).sum()))
               for i, r in enumerate(usable)]
    for objective in OBJECTIVES:
        name = f"{objective}.pt"
        weight_file = check_file(path.with_name(name), manifest["outputs"][name])
        model = network()
        model.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(usable), BATCH):
                stop = min(start + BATCH, len(usable))
                result = ranks(cosine(model(ids[start:stop], weights[start:stop]), candidates[start:stop], fps),
                               candidates[start:stop])
                for i, rank in enumerate(result, start):
                    records[i][objective] = rank
            for start in range(0, len(donors), BATCH):
                stop = min(start + BATCH, len(donors))
                target = candidates[donors[start:stop]]
                result = ranks(cosine(model(wrong[0][start:stop], wrong[1][start:stop]), target, fps), target)
                for i, rank in zip(donors[start:stop], result, strict=True):
                    records[i][objective + "_wrong"] = rank

    def aggregate(subset, fields):
        groups = defaultdict(list)
        for r in subset:
            groups[r["molecule_id"]].append(r)
        return {field: {"mrr25": fsum(fsum(1 / r[field] for r in values if r[field] <= 25) / len(values)
                                    for values in groups.values()) / len(groups),
                        "top1_scans": sum(r[field] == 1 for r in subset),
                        "top5_scans": sum(r[field] <= 5 for r in subset)}
                for field in fields} if groups else {}

    matched = [records[i] for i in donors]
    out.mkdir(exist_ok=True, parents=True)
    table = out / GRADE_ROWS
    table.write_text(json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n")
    report = dict(status="scored", scope="Held-fold designed candidates with a supplied positive and hard negatives. "
                  "This diagnostic does not measure v4 candidate recall or competition score.",
                  data_ref=data_ref, data_seal_sha256=data_pin, fit_ref=fit_ref, fit_seal_sha256=fit_pin,
                  scans=len(usable), identities=len({r["molecule_id"] for r in usable}), matched_wrong_scans=len(matched),
                  skipped_no_negative=len(source) - len(usable), metrics=aggregate(records, OBJECTIVES),
                  paired_metrics=aggregate(matched, [*OBJECTIVES, *(o + "_wrong" for o in OBJECTIVES)]),
                  rows=artifact(table), competition_submission=False)
    (out / GRADE_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


def build(out, mode, data_ref, data_pin, fit_ref=None, fit_pin=None):
    role = "train" if mode == "fit" else "validation"
    if (not re.fullmatch(rf"{OWNER}/{DATA_PREFIX}-{role}/[1-9]\d*", data_ref)
            or not re.fullmatch("[a-f0-9]{64}", data_pin)):
        raise ValueError("Supply an exact sealed data role and manifest SHA-256")
    if mode == "score" and (not re.fullmatch(rf"{OWNER}/{FIT_SLUG}/[1-9]\d*", fit_ref or "")
                            or not re.fullmatch("[a-f0-9]{64}", fit_pin or "")):
        raise ValueError("Supply the exact paired fit version and manifest SHA-256")
    source = Path(__file__).read_text().split("\ndef build(", 1)[0]
    args = (data_ref, data_pin) if mode == "fit" else (data_ref, data_pin, fit_ref, fit_pin)
    runtime = source + f'\n\n{mode}(Path("/kaggle/input"), Path("/kaggle/working"), *{args!r})\n'
    slug = FIT_SLUG if mode == "fit" else GRADE_SLUG
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    mounts = [data_ref] if mode == "fit" else [data_ref, fit_ref]
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=mode == "fit", enable_internet=False, competition_sources=[],
                dataset_sources=[], kernel_sources=mounts, docker_image=IMAGE)
    if mode == "fit":
        meta["machine_shape"] = "NvidiaTeslaT4"
    path = out / "kernel-metadata.json"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return dict(ref=meta["id"] + "/1", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=digest(path), mounts=mounts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "score"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--data-ref", required=True)
    cli.add_argument("--data-pin", required=True)
    cli.add_argument("--fit-ref")
    cli.add_argument("--fit-pin")
    print(json.dumps(build(**vars(cli.parse_args()))))
