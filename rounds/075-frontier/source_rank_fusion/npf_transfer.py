"""Apply the published NPF family prior to frozen v80 candidate lists."""

from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
from pathlib import Path
from time import monotonic

import numpy as np

from c39_request_cache import identity_function

SEAL = "npf_transfer_seal.json"
PREDICTIONS = "npf_transfer_predictions.json"
INPUTS = Path("/kaggle/input")
ARMS = ("post_npx", "author_stage", "author_stage_table_only", "stock", "terminal", "terminal_table_only")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def required(name, slug):
    found, = (p for p in INPUTS.rglob(name) if slug.lower() in (part.lower() for part in p.parts))
    return found


def read_verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed archive file {path.name}")
    return data


def write_json(path, value):
    data = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def rankings(content):
    records = csv.DictReader(StringIO(content.decode()))
    if records.fieldnames != ["molecule_id", "smiles"]:
        raise ValueError("Unexpected candidate header")
    result = {}
    for row in records:
        key = row["molecule_id"]
        entries = row["smiles"].split(";")
        if key in result or not all(entries) or len(entries) > 25:
            raise ValueError(f"Unexpected candidate list for {key}")
        result[key] = entries
    return result


def family_values(candidates, model, feature, families, ratio, family_of):
    from rdkit import Chem, RDLogger
    from author_npf import npf_score

    RDLogger.DisableLog("rdApp.*")
    known, unknown = {}, []
    for smiles in sorted(candidates):
        mol = Chem.MolFromSmiles(smiles)
        family = family_of.get(Chem.MolToInchiKey(mol)[:14]) if mol else None
        if family in families:
            known[smiles] = npf_score([float(f == family) for f in families], families, ratio)
        else:
            unknown.append(smiles)
    estimated = {}
    requested = [(smiles, feature(smiles)) for smiles in unknown]
    valid = [(smiles, vector) for smiles, vector in requested if vector is not None]
    if valid:
        scores = model.predict_proba(np.stack([vector for _, vector in valid]))
        estimated = {smiles: npf_score(p, families, ratio) for (smiles, _), p in zip(valid, scores, strict=True)}
    return known, estimated


def predict(out, parent_slug, seal_sha, count, phase_pins, source_sha):
    from author_npf import npf_train, npf_reorder

    seal_path = required("mb110_koushik_seal.json", parent_slug)
    parent = seal_path.parent
    seal = json.loads(read_verified(seal_path, seal_sha))
    if seal["status"] != "sealed" or seal["queries"] != count:
        raise ValueError("Unexpected GPU archive")
    stock = rankings(read_verified(parent / "koushik_stock.csv", seal["hashes"]["koushik_stock.csv"]))
    post_npx = rankings(read_verified(parent / "submission_pre_e180x.csv", phase_pins["submission_pre_e180x.csv"]))
    if stock.keys() != post_npx.keys() or len(stock) != count:
        raise ValueError("Stage and terminal rosters differ")
    train = required("train.parquet", "enveda-casmi26-molecule-id-mass-spectra")
    table = required("natural_products.parquet", "casmi26-natural-product-knowledge-table")
    if len(list(table.parent.rglob("natural_products.parquet"))) != 1:
        raise ValueError("Ambiguous family knowledge table")
    start = monotonic()
    model, feature, families, ratio, family_of, info = npf_train(
        train, table.parent, deadline=start + 840
    )
    candidates = set(s for source in (post_npx, stock) for slate in source.values() for s in slate[1:])
    known, estimated = family_values(candidates, model, feature, families, ratio, family_of) if info["gate_ok"] else ({}, {})
    values = {**known, **estimated}
    predictions = {}
    changes = {arm: 0 for arm in ARMS if arm not in ("post_npx", "stock")}
    for key in stock:
        predictions[key] = {"post_npx": post_npx[key], "stock": stock[key]}
        for prefix, original in (("author_stage", post_npx[key]), ("terminal", stock[key])):
            for arm, scores in ((prefix, values), (prefix + "_table_only", known)):
                permuted = npf_reorder(original, [None] + [scores.get(s) for s in original[1:]])
                if original[0] != permuted[0] or Counter(original) != Counter(permuted):
                    raise ValueError(f"NPF changed rank 1 or candidate membership for {key}")
                changes[arm] += permuted != original
                predictions[key][arm] = permuted
    pred = write_json(out / PREDICTIONS, predictions)
    write_json(out / SEAL, dict(
        status="sealed", source_code_sha256=source_sha, gpu_seal_sha256=seal_sha,
        phase_pins=phase_pins, author_gate=info, table_sha256=digest(table),
        round="MB110", n=count, unique_nonleaders=len(candidates), direct=len(known),
        model_estimated=len(estimated), changed_queries=changes, prediction_sha256=pred,
        seconds=monotonic() - start
    ))
    print("Finished NPF", info, changes, flush=True)


def measure(rows, arm, baseline):
    def rr(rank):
        return 1 / rank if rank else 0.0
    delta = np.asarray([rr(row[arm]) - rr(row[baseline]) for row in rows])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["scaffold"]].append(i)
    sums = np.asarray([delta[group].sum() for group in groups.values()])
    sizes = np.asarray([len(group) for group in groups.values()])
    ids = np.random.default_rng(20261128).integers(0, len(sums), (4000, len(sums)))
    interval = np.quantile(sums[ids].sum(1) / sizes[ids].sum(1), [.025, .975]).tolist()
    cutoffs = {}
    for k in (1, 5, 25):
        good = [row for row in rows if 0 < row[arm] <= k]
        cutoffs[k] = dict(count=len(good), gained=[r["molecule_id"] for r in good if not 0 < r[baseline] <= k],
                          lost=[r["molecule_id"] for r in rows if 0 < r[baseline] <= k and not 0 < r[arm] <= k])
    return dict(mrr25=sum(rr(row[arm]) for row in rows) / len(rows),
                delta_mrr25=float(delta.mean()), paired_generic_scaffold_95=interval, cutoffs=cutoffs)


def score(out, parent_slug, sealed_sha, label_file, label_sha, control_file):
    from io import BytesIO
    import pyarrow.parquet as pq

    seal_path = required(SEAL, parent_slug)
    seal = json.loads(read_verified(seal_path, sealed_sha))
    predictions = json.loads(read_verified(seal_path.parent / PREDICTIONS, seal["prediction_sha256"]))
    if seal["status"] != "sealed" or set(seal["changed_queries"]) != set(ARMS) - {"post_npx", "stock"}:
        raise ValueError("Unexpected blind protocol")
    identify = identity_function()
    labels = pq.read_table(BytesIO(read_verified(label_file, label_sha)),
                           columns=["molecule_id", "truth_smiles", "truth_key", "scaffold"]).to_pylist()
    if set(predictions) != {row["molecule_id"] for row in labels} or len(predictions) != len(labels):
        raise ValueError("Predictions and independent label roster differ")
    controls = json.loads(control_file.read_bytes())
    rows = []
    for row in labels:
        mid = row["molecule_id"]
        truth = identify(row["truth_smiles"])
        if truth is None or truth[0] != row["truth_key"]:
            raise ValueError(f"Label normalization failed for {mid}")
        scored = {name: next((i for i, smiles in enumerate(predictions[mid][name], 1)
                             if identify(smiles) == truth), 0) for name in ARMS}
        if any(scored[k] != controls[mid][k] for k in ("post_npx", "stock")):
            raise ValueError(f"Baseline ranks failed to reproduce {mid}")
        rows.append(dict(molecule_id=mid, scaffold=row["scaffold"], **scored))
    effect = {arm: measure(rows, arm, "stock" if arm in ("stock", "terminal", "terminal_table_only") else "post_npx")
              for arm in ARMS}
    path = out / "npf_transfer_per_query.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "npf_transfer_metrics.json", dict(
        status="scored", prediction_seal_sha256=sealed_sha, labels_sha256=label_sha,
        controls_matching=2 * len(labels), author_predict=seal, results=effect,
        per_query_sha256=digest(path)
    ))
    print("NPF effect", effect, flush=True)
