"""Compare the width and composition of mass-matched negative decks."""

import argparse
import inspect
import json
import re
from hashlib import file_digest, sha256
from pathlib import Path
from time import monotonic


OWNER = "jiyujia"
DECK_PREFIX = "enveda-075-native-broad-pool"
MEASURED_PREFIX = "enveda-075-native-candidate-objective"
FIT_SLUG = "enveda-075-native-broad-contrast-fit"
SCORE_SLUG = "enveda-075-native-broad-contrast-score"
DECK_SEAL = "native_broad_pool_seal.json"
DECKS = "native_broad_pool_decks.parquet"
NEGATIVES = "native_broad_pool_structures.parquet"
FIT_SEAL = "native_broad_contrast_fit_seal.json"
SCORE_SEAL = "native_broad_contrast_score.json"
SCORE_ROWS = "native_broad_contrast_rows.json"
WIDTHS = {"hard64": 64, "random64": 64, "random256": 256, "hybrid256": 256}
BROAD_BATCH = 64


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_pools(inputs, role, measured_ref, measured_pin, pool_ref, pool_pin):
    import numpy as np
    import pyarrow.parquet as pq

    path = mounted(inputs, pool_ref, DECK_SEAL)
    if digest(path) != pool_pin:
        raise ValueError("Broad pool manifest checksum differs")
    seal = json.loads(path.read_bytes())
    if (seal["status"] != "sealed" or seal["role"] != role or seal["measured_ref"] != measured_ref
            or seal["measured_seal_sha256"] != measured_pin or seal["width_includes_positive"] != WIDTHS
            or seal["models_trained"] != 0 or seal["competition_submission"] is not False
            or set(seal["outputs"]) != {DECKS, NEGATIVES}):
        raise ValueError("Broad pool does not bind the isolated measured role")
    measured, positive, scans = load_data(inputs, measured_ref, measured_pin, role)
    if seal["measured_outputs"] != measured["outputs"]:
        raise ValueError("Broad pool references different measured arrays")
    structures, decks = (pq.read_table(check_file(path.with_name(name), seal["outputs"][name])).to_pylist()
                         for name in (NEGATIVES, DECKS))
    if len(decks) != seal["queries"] or len(structures) != seal["catalogue_literals"]:
        raise ValueError("Broad pool role counts differ")
    ids = {item["catalog_index"]: i for i, item in enumerate(structures)}
    keys = [item["tie_key"] for item in structures]
    raw = [item["morgan_r2_1024"] for item in structures]
    if (len(ids) != len(structures) or not all(isinstance(b, bytes) and len(b) == 128 for b in raw)
            or not all(re.fullmatch("[a-f0-9]{64}", key) for key in keys)):
        raise ValueError("The negative catalogue has invalid IDs, fingerprints or stable rank keys")
    negative = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, 128)
    cohort, seen = [], set()
    for row in decks:
        offset = row["parquet_row"]
        query = scans[offset]
        if (offset in seen or row["positive_structure_index"] != query["structure_index"]
                or row["molecule_id"] != query["molecule_id"] or row["spectrum_id"] != query["spectrum_id"]
                or row["precursor_mz"] != query["precursor_mz"]
                or row["wrong_spectrum_parquet_row"] != query["wrong_spectrum_parquet_row"]
                or not re.fullmatch("[a-f0-9]{64}", row["positive_tie_key"])):
            raise ValueError("A deck does not match its frozen positive spectrum")
        seen.add(offset)
        for name, width in WIDTHS.items():
            entries = row[name]
            if (len(entries) != len(set(entries)) or len(entries) >= width
                    or any(value not in ids for value in entries)
                    or any(keys[ids[value]] == row["positive_tie_key"] for value in entries)):
                raise ValueError(f"Invalid candidate members in {name}")
            row[name] = [ids[value] for value in entries]
        if all(len(row[arm]) == width - 1 for arm, width in WIDTHS.items()):
            cohort.append(row)
    if len(cohort) != seal["counts"].get("full256", 0) or not cohort:
        raise ValueError("No compatible, fully matched 64/256-deck cohort")
    return cohort, scans, positive, negative, keys


def tokens(cohort, scans, view):
    import numpy as np
    import torch

    arrays = []
    for row in cohort:
        query = scans[row["parquet_row"]]
        if view == "real":
            arrays.append(binned(query))
        elif view == "wrong":
            donor = scans[row["wrong_spectrum_parquet_row"]]
            precursor = query["precursor_mz"]
            if donor["molecule_id"] == query["molecule_id"] or abs(donor["precursor_mz"] - precursor) > 1e-5 * precursor:
                raise ValueError("The fixed wrong spectrum does not satisfy the measured window")
            arrays.append(binned(donor, precursor))
        else:
            arrays.append((np.zeros(2 * PEAKS, dtype=np.int32), np.zeros(2 * PEAKS, dtype=np.float32)))
    ids, weights = zip(*arrays, strict=True)
    return torch.from_numpy(np.stack(ids)), torch.from_numpy(np.stack(weights))


def energies(logits, rows, arm, positive, negative):
    import numpy as np
    import torch
    from torch.nn import functional as F

    truth = positive[[row["positive_structure_index"] for row in rows]]
    competitors = np.unpackbits(negative[[row[arm] for row in rows]], axis=-1, bitorder="little")
    features = np.concatenate((truth[:, None, :], competitors), axis=1)
    keys = F.normalize(torch.from_numpy(features).to(device=logits.device, dtype=logits.dtype), dim=2)
    spectrum = F.normalize(logits.sigmoid(), dim=1)
    return torch.einsum("nd,nkd->nk", spectrum, keys)


def batches(size):
    for start in range(0, size, BROAD_BATCH):
        yield start, min(start + BROAD_BATCH, size)


def fit(inputs, out, data):
    import torch
    from torch.nn import functional as F

    start = monotonic()
    if not torch.cuda.is_available():
        raise ValueError("Expected the configured Kaggle GPU")
    torch.set_num_threads(4)
    cohort, scans, positive, negative, _ = read_pools(inputs, "train", *data)
    ids, weights = (value.to("cuda") for value in tokens(cohort, scans, "real"))
    out.mkdir(exist_ok=True, parents=True)
    losses, outputs = {}, {}
    for arm in WIDTHS:
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        model = network().to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        losses[arm] = []
        for epoch in range(EPOCHS):
            total = 0.
            permutation = torch.randperm(len(cohort), generator=rng).tolist()
            for start_batch, end_batch in batches(len(cohort)):
                order = permutation[start_batch:end_batch]
                logits = model(ids[order], weights[order])
                score = energies(logits, [cohort[i] for i in order], arm, positive, negative) / TEMPERATURE
                value = F.cross_entropy(score, torch.zeros(len(order), dtype=torch.long, device="cuda"))
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                optimizer.step()
                total += float(value.detach()) * len(order)
            losses[arm].append(total / len(cohort))
            print(json.dumps(dict(deck=arm, epoch=epoch + 1, loss=losses[arm][-1]), allow_nan=False), flush=True)
        path = out / f"{arm}.pt"
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, path)
        outputs[path.name] = artifact(path)
        del model, optimizer
    manifest = dict(status="sealed", role="fit_only", inputs=list(data), decks=WIDTHS, queries=len(cohort),
                    seed=SEED, epochs=EPOCHS, gpu=torch.cuda.get_device_name(), losses=losses, outputs=outputs,
                    seconds=monotonic() - start, competition_submission=False)
    (out / FIT_SEAL).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def rank_matrix(model, cohort, scans, view, positive, negative, keys):
    import torch

    if not cohort:
        return []
    source, weights = tokens(cohort, scans, view)
    result = []
    with torch.inference_mode():
        for start, stop in batches(len(cohort)):
            rows = cohort[start:stop]
            logits = model(source[start:stop], weights[start:stop])
            by_query = [{} for _ in rows]
            for deck in WIDTHS:
                scores = energies(logits, rows, deck, positive, negative).tolist()
                for row, values, ranks in zip(rows, scores, by_query, strict=True):
                    head = values[0]
                    earlier = row["positive_tie_key"]
                    ranks[deck] = 1 + sum(value > head or (value == head and keys[index] < earlier)
                                          for value, index in zip(values[1:], row[deck], strict=True))
            result.extend(by_query)
    return result


def summarize(rows, fields):
    from math import fsum

    metrics = {}
    for arm, view in fields:
        matched = [row[arm][view] for row in rows if view in row[arm]]
        if not matched:
            continue
        for deck in WIDTHS:
            ranks = [result[deck] for result in matched]
            metrics[f"{arm}/{view}/{deck}"] = dict(queries=len(ranks),
                                                   mrr25=fsum(1 / r for r in ranks if r <= 25) / len(ranks),
                                                   top1=sum(r == 1 for r in ranks), top5=sum(r <= 5 for r in ranks),
                                                   top25=sum(r <= 25 for r in ranks))
    return metrics


def score(inputs, out, data, fit_ref, fit_pin):
    import torch

    torch.set_num_threads(4)
    path = mounted(inputs, fit_ref, FIT_SEAL)
    if digest(path) != fit_pin:
        raise ValueError("Broad fit seal digest differs")
    manifest = json.loads(path.read_bytes())
    if (manifest["status"] != "sealed" or manifest["role"] != "fit_only" or manifest["decks"] != WIDTHS
            or manifest["inputs"][0] == data[0] or manifest["inputs"][2] == data[2]
            or manifest["competition_submission"] is not False or set(manifest["outputs"]) != {f"{d}.pt" for d in WIDTHS}):
        raise ValueError("Broad holdout received a mixed-role fit")
    cohort, scans, positive, negative, keys = read_pools(inputs, "validation", *data)
    pair = [i for i, row in enumerate(cohort) if row["wrong_spectrum_parquet_row"] is not None]
    records = [dict(molecule_id=row["molecule_id"], parquet_row=row["parquet_row"],
                    wrong_spectrum_parquet_row=row["wrong_spectrum_parquet_row"]) for row in cohort]
    for arm in WIDTHS:
        name = f"{arm}.pt"
        weight = check_file(path.with_name(name), manifest["outputs"][name])
        model = network()
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        for row in records:
            row[arm] = {}
        for view in ("real", "wrong", "zero"):
            indices = pair if view == "wrong" else list(range(len(cohort)))
            predicted = rank_matrix(model, [cohort[i] for i in indices], scans, view, positive, negative, keys)
            for i, ranks in zip(indices, predicted, strict=True):
                records[i][arm][view] = ranks
    out.mkdir(exist_ok=True, parents=True)
    rows = out / SCORE_ROWS
    rows.write_text(json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n")
    fields = [(deck, view) for deck in WIDTHS for view in ("real", "wrong", "zero")]
    report = dict(status="scored", inputs=list(data), fit_ref=fit_ref, fit_seal_sha256=fit_pin,
                  queries=len(records), matched_wrong=len(pair), primary_deck="random256",
                  metrics=summarize(records, fields), paired_metrics=summarize([records[i] for i in pair], fields),
                  rows=artifact(rows), competition_submission=False)
    (out / SCORE_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def build(out, mode, measured_ref, measured_pin, pool_ref, pool_pin, fit_ref=None, fit_pin=None):
    import native_candidate_objective_fit as base

    role = "train" if mode == "fit" else "validation"
    if (measured_ref != f"{OWNER}/{MEASURED_PREFIX}-{role}/2"
            or pool_ref != f"{OWNER}/{DECK_PREFIX}-{role}/1"
            or not all(re.fullmatch("[a-f0-9]{64}", p) for p in (measured_pin, pool_pin))):
        raise ValueError("Bind exact role-specific measured and broad pool input versions")
    if mode == "score" and (fit_ref != f"{OWNER}/{FIT_SLUG}/1" or not re.fullmatch("[a-f0-9]{64}", fit_pin or "")):
        raise ValueError("Bind exact fit artifact on the independent score role")
    constants = ("PEAKS", "BINS", "BIN_WIDTH", "WIDTH", "FINGERPRINT", "EPOCHS", "SEED",
                 "TEMPERATURE", "DATA_SEAL", "STRUCTURES", "QUERIES")
    preamble = "\n".join(f"{name}={getattr(base, name)!r}" for name in constants)
    shared = "\n\n".join(inspect.getsource(getattr(base, name)) for name in
                         ("mounted", "check_file", "load_data", "binned", "network", "artifact"))
    body = Path(__file__).read_text().split("\ndef build(", 1)[0]
    args = ((measured_ref, measured_pin, pool_ref, pool_pin),)
    if mode == "score":
        args += (fit_ref, fit_pin)
    runtime = body + f'\n\n{preamble}\n\n{shared}\n{mode}(Path("/kaggle/input"), Path("/kaggle/working"), *{args!r})\n'
    slug = FIT_SLUG if mode == "fit" else SCORE_SLUG
    mounts = [measured_ref, pool_ref] if mode == "fit" else [measured_ref, pool_ref, fit_ref]
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=mode == "fit", enable_internet=False, competition_sources=[],
                    dataset_sources=[], kernel_sources=mounts, docker_image=base.IMAGE)
    if mode == "fit":
        metadata["machine_shape"] = "NvidiaTeslaT4"
    path = out / "kernel-metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(ref=metadata["id"] + "/1", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=digest(path), mounts=mounts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "score"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--measured-ref", required=True)
    cli.add_argument("--measured-pin", required=True)
    cli.add_argument("--pool-ref", required=True)
    cli.add_argument("--pool-pin", required=True)
    cli.add_argument("--fit-ref")
    cli.add_argument("--fit-pin")
    print(json.dumps(build(**vars(cli.parse_args()))))
