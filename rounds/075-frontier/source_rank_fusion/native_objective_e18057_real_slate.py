"""Replay native retrieval checkpoints on the frozen E18057 strict PubChem pool."""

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
import native_objective_nonh_fit as nonh
from los_e18057_fpnet_cache import BLIND
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
SLUG = "enveda-075-native-objective-e18057-slate"
PARENT_VERSION = 2
ADAPTED_GRADE_SLUG = "enveda-075-e18057-native-adapt-score"
COLAB_ADAPT_DATASET = "jiyujia/enveda-075-nonh-colab-weights/1"
NEURAL_SEAL = "e18057_native_objective_slate_seal.json"
NEURAL_PREDICTIONS = "e18057_native_objective_slate_predictions.json"
NEURAL_RESULT = "e18057_native_objective_slate_result.json"
NEURAL_ROWS = "e18057_native_objective_slate_rows.csv"
WIDE_MODES = ("real", "zero", "matched_real", "matched_wrong")
PAIR_DA = 10.
RRF_OFFSET = 20
FEATURE_BATCH = 384
STRICT_COUNT = 856464
STRICT_DISTINCT = 856463


def bind_blind(pins):
    import pyarrow.parquet as pq
    from collections import Counter, defaultdict
    import numpy as np

    ids, _, _, masses, proposed, _ = frozen_inputs(pins)
    archive = mounted(pins["blind_ref"].split("/")[1], "blind_manifest.json")
    manifest = checked(archive, QUERY_MANIFEST)
    test = archive.with_name("test.parquet")
    if ((manifest["status"], manifest["molecules"], manifest["spectra"]) != ("frozen", 57, 201)
            or manifest["files"]["test.parquet"] != QUERY_PIN or digest(test) != QUERY_PIN):
        raise ValueError("The original measured E18057 rows changed")
    fields = ["molecule_id", "spectrum_id", "adduct", "instrument_type", "ionization_mode",
              "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    raw = pq.read_table(test, columns=fields).to_pylist()
    groups = defaultdict(list)
    for row in raw:
        adduct = row["adduct"]
        peak = np.asarray(row["ms2_mzs"], dtype="<f8")
        strength = np.asarray(row["ms2_normalized_intensities"], dtype="<f8")
        if (adduct not in SHIFTS or row["instrument_type"] != "timsTOF"
                or row["ionization_mode"] != ("positive" if adduct.endswith("+") else "negative")
                or not 0 < row["precursor_mz"] < float("inf") or peak.ndim != 1
                or peak.shape != strength.shape or np.count_nonzero(
                    np.isfinite(peak) & np.isfinite(strength) & (peak > 0) & (strength > 0)) < 4):
            raise ValueError("A native adduct or its intact measured peaks are out of scope")
        row["peak_signature"] = sha256(peak.tobytes() + strength.tobytes()).hexdigest()
        groups[row["molecule_id"]].append(row)
    if len(raw) != 201 or len({r["spectrum_id"] for r in raw}) != 201 or set(groups) != set(ids):
        raise ValueError("The native query roster changed")
    stock, stock_pin = original_stock()
    side = mounted(pins["c34_all_ref"].split("/")[1], CONTROL_SEAL)
    base = checked(side, pins["c34_all_seal"])
    lists = checked(side.with_name(CONTROL_PREDICTIONS), base["rankings_sha256"])
    expect = {k: pins[k] for k in ("strict_ref", "strict_seal", "cache_ref", "cache", "proposal_ref", "proposal", "c34")}
    if (base["status"] != "sealed" or base["inputs"] != expect or base["stock_payload_sha256"] != stock_pin
            or base["source_rows"] != STRICT_COUNT or base["distinct_literals"] != STRICT_DISTINCT
            or set(lists) != set(ids) or set(stock) != set(ids)):
        raise ValueError("The same-pool C34 control or stock scope changed")
    pair = {}
    for row in raw:
        energy = energy_key(row["collision_energy_ev"])
        if not energy:
            continue
        options = [(abs(other["precursor_mz"] - row["precursor_mz"]), other["spectrum_id"], other) for other in raw
                   if other["molecule_id"] != row["molecule_id"] and other["adduct"] == row["adduct"]
                   and other["peak_signature"] != row["peak_signature"]
                   and energy_key(other["collision_energy_ev"]) == energy
                   and abs(other["precursor_mz"] - row["precursor_mz"]) <= PAIR_DA]
        if options:
            pair[row["spectrum_id"]] = min(options, key=lambda x: x[:2])[-1]
    return (ids, dict(zip(ids, masses.tolist(), strict=True)), proposed, groups, pair, stock, lists,
            {q: dict(Counter(r["adduct"] for r in group)) for q, group in groups.items()})


def model_specs(pins):
    import torch

    parent_path = mounted(pins["parent_ref"].split("/")[1], PARENT_SEAL)
    parent = checked(parent_path, pins["parent_pin"])
    if (parent["status"] != "sealed" or parent["scope"] != "fit_only"
            or parent["data_ref"] != PARENT_TRAIN or parent["data_seal_sha256"] != pins["train_pin"]
            or parent["competition_submission"] is not False or tuple(parent["objectives"]) != OBJECTIVES):
        raise ValueError("The fitted H+ comparator does not match the original training seal")
    for objective_name in OBJECTIVES:
        proof = parent["outputs"][objective_name + ".pt"]
        path = parent_path.with_name(objective_name + ".pt")
        if path.stat().st_size != proof["bytes"] or digest(path) != proof["sha256"]:
            raise ValueError("The fitted H+ tensor bytes changed")
        model = network()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        yield "hplus_" + objective_name, model.eval(), {}
    if not pins.get("adapted_ref"):
        return
    adapted_path = mounted(pins["adapted_ref"].split("/")[1], ADAPT_SEAL)
    adapted = checked(adapted_path, pins["adapted_pin"])
    ion_map = adapted["ion_map"]
    if (adapted["status"] != "sealed" or adapted["scope"] != "fit_only"
            or adapted["data_ref"] != ADAPT_TRAIN or adapted["parent_ref"] != pins["parent_ref"]
            or adapted["parent_sha256"] != pins["parent_pin"] or adapted["parent_train_sha256"] != pins["train_pin"]
            or adapted["competition_submission"] is not False or tuple(adapted["arms"]) != ADAPT_ARMS
            or sorted(ion_map.values()) != list(range(1, len(ion_map) + 1)) or not set(ion_map) <= set(SHIFTS)):
        raise ValueError("The non-H adapters do not bind the exact separated experiment")
    for arm in ADAPT_ARMS[1:]:
        path = adapted_path.with_name(arm + ".pt")
        proof = adapted["outputs"][path.name]
        if path.stat().st_size != proof["bytes"] or digest(path) != proof["sha256"]:
            raise ValueError("The non-H adapter bytes changed")
        model = adaptation(ion_map)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        yield arm, model.eval(), ion_map


def neural_vectors(groups, pairs, models):
    from collections import defaultdict
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    rows, vectors = [], {}
    positions = defaultdict(dict)
    for q, scans in groups.items():
        selected = [r for r in scans if r["spectrum_id"] in pairs]
        for view, subset in (("real", scans), ("zero", scans), ("matched_real", selected), ("matched_wrong", selected)):
            if subset:
                positions[q][view] = []
            for r in subset:
                seed = pairs[r["spectrum_id"]] if view == "matched_wrong" else r
                data = (np.zeros(2 * PEAKS, dtype=np.int32), np.zeros(2 * PEAKS, dtype=np.float32)) if view == "zero" else binned(
                    seed, precursor=r["precursor_mz"])
                positions[q][view].append((len(rows), r["adduct"]))
                rows.append((data, r["adduct"]))
    ids = torch.from_numpy(np.stack([row[0][0] for row in rows]))
    weights = torch.from_numpy(np.stack([row[0][1] for row in rows]))
    for name, model, ions in models:
        ion_ids = torch.tensor([ions.get(r[1], 0) for r in rows], dtype=torch.long)
        with torch.inference_mode():
            logits = model(ids, weights, ion_ids) if ions else model(ids, weights)
            scores = normalize(logits.sigmoid(), dim=1).numpy()
        for q, views in positions.items():
            for view, indexes in views.items():
                slots = defaultdict(list)
                for index, ion in indexes:
                    slots[ion].append(index)
                # Equal mass-spectrometric acquisitions within ion, then equal ions.
                vectors[q, name, view] = np.mean(
                    [scores[indexes].mean(axis=0) for indexes in slots.values()], axis=0, dtype=np.float32)
    return vectors


def mono_mass(formula, elements):
    from math import fsum

    fields = re.findall(r"([A-Z][a-z]?)([1-9]\d*)?", formula)
    if not fields or "".join(el + count for el, count in fields) != formula:
        raise ValueError(f"The strict nonisotopic formula cannot be interpreted: {formula}")
    return fsum(elements.GetMostCommonIsotopeMass(el) * (int(count) if count else 1) for el, count in fields)


def encode_batch(records):
    from collections import Counter
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    norm = rdMolStandardize.TautomerEnumerator()
    generator = GetMorganGenerator(radius=2, fpSize=FINGERPRINT)
    output, fingerprints = [], []
    for cid, literal in records:
        mol = Chem.MolFromSmiles(literal)
        if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1 or any(
                atom.GetIsotope() for atom in mol.GetAtoms()):
            raise ValueError("A sealed strict PubChem row is no longer neutral single-component nonisotopic")
        exact = rdMolDescriptors.CalcExactMolWt(mol)
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1).items()))
        Chem.RemoveStereochemistry(mol)
        normalized = norm.Canonicalize(mol)
        key = Chem.MolToInchiKey(normalized)[:14]
        bits = generator.GetFingerprintAsNumPy(normalized).astype(np.float32)
        scale = float(bits.sum()) ** .5
        identity = (key, heavy) if len(key) == 14 and heavy and scale else None
        fingerprints.append(bits / scale if identity else np.zeros(FINGERPRINT, dtype=np.float32))
        output.append((cid, literal, identity, exact))
    return output, np.stack(fingerprints)


def top_unique(items):
    ranked, claimed = [], set()
    for value, cid, literal, key in sorted(items, key=lambda r: (-r[0], r[1], r[2])):
        if key not in claimed:
            claimed.add(key)
            ranked.append((value, cid, literal, key))
        if len(ranked) == FULL_LIMIT:
            break
    return ranked


def rank_windows(candidates, masses, proposed, vectors):
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from time import monotonic
    import numpy as np
    from rdkit import Chem

    started = monotonic()
    routes = defaultdict(set)
    for q, arms in proposed.items():
        for fs in arms.values():
            for f in fs:
                routes[f].add(q)
    keys = defaultdict(list)
    for index in vectors:
        keys[index[0]].append(index)
    encoded = pruned = rejected = 0
    buckets, counts = {}, {}
    elements = Chem.GetPeriodicTable()
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as pool:
        for formula, members in candidates.items():
            formula_mass = mono_mass(formula, elements)
            target = [q for q in sorted(routes[formula]) if abs(masses[q] - formula_mass) <= masses[q] * 1e-5 + 1e-7]
            if not target:
                pruned += len(members)
                continue
            index = [key for q in target for key in keys[q]]
            matrix = np.stack([vectors[k] for k in index])
            ranked = {key: [] for key in index}
            per_q = dict.fromkeys(target, 0)
            offsets = list(range(0, len(members), FEATURE_BATCH))
            # Keep only a few fingerprint blocks in flight, even for very large formulas.
            for start in range(0, len(offsets), 6):
                tasks = [members[i:i + FEATURE_BATCH] for i in offsets[start:start + 6]]
                for records, fingerprint in pool.map(encode_batch, tasks):
                    encoded += len(records)
                    rejected += sum(key is None for _, _, key, _ in records)
                    if any(abs(actual - formula_mass) > 1e-7 for _, _, _, actual in records):
                        raise ValueError("Neutral elemental mass disagrees with the exact strict literal mass")
                    mass = np.asarray([item[3] for item in records], dtype=np.float64)
                    eligible = {q: np.flatnonzero(np.abs(mass - masses[q]) <= masses[q] * 1e-5) for q in target}
                    for q, columns in eligible.items():
                        per_q[q] += len(columns)
                    scores = matrix @ fingerprint.T
                    if not np.isfinite(scores).all():
                        raise ValueError("Nonfinite neural cosine on strict ranked candidates")
                    for i, k in enumerate(index):
                        additions = ((float(scores[i, j]), *records[j][:3]) for j in eligible[k[0]] if records[j][2] is not None)
                        ranked[k] = top_unique((*ranked[k], *additions))
            counters = {q: n for q, n in per_q.items() if n}
            counts[formula] = counters
            buckets[formula] = ranked
            print(json.dumps(dict(formula=formula, encoded=encoded, mass_pruned=pruned)), flush=True)
    return buckets, counts, dict(encoded=encoded, mass_pruned=pruned, failed_identity=rejected,
                                 feature_seconds=monotonic() - started)


def blend(c34, neural, identify):
    c34_keys = {}
    for i, literal in enumerate(c34, 1):
        key = identify(literal)
        if key is None or key in c34_keys:
            raise ValueError("Candidate identity in the frozen C34 control is invalid or duplicated")
        c34_keys[key] = (1 / (RRF_OFFSET + i), literal, i)
    scores = dict(c34_keys)
    for i, literal in enumerate(neural, 1):
        key = identify(literal)
        if key is None:
            raise ValueError("Candidate identity for a neural proposal changed under independent scoring chemistry")
        previous, representation, tie = c34_keys.get(key, (0, literal, FULL_LIMIT + i))
        scores[key] = (previous + 1 / (RRF_OFFSET + i), representation, tie)
    return [literal for score, literal, tie in sorted(scores.values(), key=lambda r: (-r[0], r[2], r[1]))[:FULL_LIMIT]]


def predict(out, pins):
    from rdkit import RDLogger, rdBase
    from time import monotonic
    import torch

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3" or any(inputs.rglob("labels.parquet")):
        raise ValueError("Prediction requires metric RDKit and a label-free mount set")
    torch.set_num_threads(1)
    ids, masses, proposed, groups, pairs, stock, controls, profile = bind_blind(pins)
    strict, candidates, literals = read_candidates(pins, proposed)
    if (strict["output_rows"], len(literals), strict["sha256"]) != (STRICT_COUNT, STRICT_DISTINCT, pins["strict_bytes"]):
        raise ValueError("Exact strict candidate universe changed")
    del literals
    vectors = neural_vectors(groups, pairs, model_specs(pins))
    buckets, counts, runtime = rank_windows(candidates, masses, proposed, vectors)
    if runtime["encoded"] + runtime["mass_pruned"] != STRICT_DISTINCT:
        raise ValueError("This replay did not account for every strict candidate literal")
    identify = identity_function()
    ranks = {}
    for q in ids:
        matched = [r for r in groups[q] if r["spectrum_id"] in pairs]
        arms = {}
        for arm, formulas in proposed[q].items():
            searched = sum(counts.get(f, {}).get(q, 0) for f in formulas)
            previous = controls[q][arm]["native_10ppm"]
            c34 = [row["smiles"] for row in previous["full_top100"]]
            if searched != previous["scoreable"]:
                raise ValueError("Routed literal count differs from the independent uncapped C34 run")
            modes = {}
            for key in vectors:
                if key[0] != q:
                    continue
                name, view = key[1:]
                best = top_unique(row for f in formulas for row in buckets.get(f, {}).get(key, ()))
                pure = [row[2] for row in best]
                combined = blend(c34, pure, identify)
                modes.setdefault(name, {})[view] = dict(neural=pure, rrf=combined)
            arms[arm] = dict(c34=c34, routed_literals=searched, by_model=modes)
        ranks[q] = dict(stock=stock[q], arms=arms, ion_profile=profile[q], matched_scans=len(matched),
                        wrong_donors=sorted({pairs[r["spectrum_id"]]["molecule_id"] for r in matched}))
    pin = emit(out / NEURAL_PREDICTIONS, ranks)
    evidence = dict(status="sealed", competition_submission=False, labels_mounted=False, cases=57, scans=201,
                    frozen_scope="strict PubChem original four formula arms and exact C34 neutral +/-10 ppm windows",
                    checkpoint_refs=pins, predictions_sha256=pin, full_top=FULL_LIMIT, first_unchanged=STOCK_HEAD,
                    strict_distinct=STRICT_DISTINCT, formula_windows=len(candidates),
                    variants=sorted({k[1] for k in vectors}), matched_queries=sum(bool(r["matched_scans"]) for r in ranks.values()),
                    matched_scans=len(pairs), wrong_scope="different blind case, same native ion and finite CE tuple, nearest precursor within 10 Da",
                    rrf_offset=RRF_OFFSET, runtime=runtime, elapsed_s=monotonic() - started)
    emit(out / NEURAL_SEAL, evidence)
    print(json.dumps({k: evidence[k] for k in ("status", "variants", "matched_queries", "elapsed_s")}), flush=True)


def metrics(rows, name):
    from math import fsum

    return dict(cases=len(rows), **{f"top{k}": sum(0 < r[name] <= k for r in rows) for k in (1, 5, 25, 100)},
                mrr25=fsum(1 / r[name] for r in rows if 0 < r[name] <= 25) / len(rows))


def grade(out, pins):
    import csv
    from collections import defaultdict
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = mounted(pins["predict_ref"].split("/")[1], NEURAL_SEAL)
    proof = checked(path, pins["predict_seal"])
    result = checked(path.with_name(NEURAL_PREDICTIONS), proof["predictions_sha256"])
    lp = mounted(pins["labels_ref"].split("/")[1], "labels.parquet")
    if (digest(lp) != pins["labels_sha256"] or proof["status"] != "sealed" or proof["labels_mounted"]
            or proof["competition_submission"] or proof["cases"] != 57 or proof["scans"] != 201
            or proof["strict_distinct"] != STRICT_DISTINCT or proof["first_unchanged"] != 20
            or proof["runtime"]["encoded"] + proof["runtime"]["mass_pruned"] != STRICT_DISTINCT):
        raise ValueError("The blind export or independent truth seal changed")
    labels = pq.read_table(lp, columns=["molecule_id", "truth_smiles", "truth_key", "heavy",
                                      "generic_murcko", "primary_adduct"]).to_pylist()
    if len(labels) != 57 or set(result) != {r["molecule_id"] for r in labels} or len(
            {r["generic_murcko"] for r in labels}) != 57:
        raise ValueError("Independent grade is not the exact unique-scaffold E18057 roster")
    identify = identity_function()
    rows = []
    for label in sorted(labels, key=lambda r: r["molecule_id"]):
        q = label["molecule_id"]
        expected = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != expected:
            raise ValueError("Stored truth does not match the official normalized identity")
        item = result[q]
        original = item["stock"]
        row = dict(molecule_id=q, primary_adduct=label["primary_adduct"], matched_scans=item["matched_scans"],
                   stock_rank=first_rank(original, expected, identify))
        if set(item["arms"]) != set(ARMS):
            raise ValueError("The same four blind formulas must be evaluated")
        for arm, enclosure in item["arms"].items():
            c34 = enclosure["c34"]
            row[f"{arm}/c34/rank"] = first_rank(c34, expected, identify)
            if sorted(enclosure["by_model"]) != proof["variants"]:
                raise ValueError("This blind output omitted a fitted checkpoint")
            for model, modes in enclosure["by_model"].items():
                if set(modes) != set(WIDE_MODES if item["matched_scans"] else WIDE_MODES[:2]):
                    raise ValueError("The paired wrong-spectrum control is not symmetric")
                for view, rankings in modes.items():
                    if rankings["rrf"] != blend(c34, rankings["neural"], identify):
                        raise ValueError("Candidate rank fusion differs from its predefined method")
                    for kind, items in rankings.items():
                        keys = set(map(identify, items))
                        if len(items) > FULL_LIMIT or None in keys or len(keys) != len(items):
                            raise ValueError("The shortlist has invalid or duplicate competition identities")
                        prefix = f"{arm}/{model}/{view}/{kind}"
                        row[prefix + "/rank"] = first_rank(items, expected, identify)
                        hybrid = conservative(original, items, identify)
                        if hybrid[:20] != original[:20] or len(hybrid) > 25:
                            raise ValueError("The production-like replay changed a protected slot")
                        row[prefix + "/tail_rank"] = first_rank(hybrid, expected, identify)
        rows.append(row)
    if sum(r["stock_rank"] > 0 for r in rows) != 1:
        raise ValueError("Stock control failed the independent one-hit replay")
    cohorts = defaultdict(list)
    for row in rows:
        cohorts["all"].append(row)
        cohorts[row["primary_adduct"]].append(row)
    groups = {}
    for name, cohort in cohorts.items():
        fields = sorted({key for row in cohort for key in row if key.endswith(("rank", "/rank"))})
        groups[name] = {key: metrics([r for r in cohort if key in r], key) for key in fields}
        for key in fields:
            if "/matched_real/" in key:
                wrong = key.replace("/matched_real/", "/matched_wrong/")
                groups[name][key]["paired_delta_vs_wrong"] = groups[name][key]["mrr25"] - groups[name][wrong]["mrr25"]
    output = out / NEURAL_ROWS
    columns = sorted({k for r in rows for k in r})
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    emit(out / NEURAL_RESULT, dict(status="scored", competition_submission=False, cases=57,
                                  prescored_checkpoint_refs=proof["checkpoint_refs"], prediction_ref=pins["predict_ref"],
                                  prediction_seal_sha256=pins["predict_seal"], labels_sha256=pins["labels_sha256"],
                                  rows_sha256=digest(output), groups=groups))


def build(stage, out, parent_ref=None, parent_seal=None, adapted_ref=None, adapted_seal=None,
          predict_ref=None, predict_seal=None):
    ref = json.loads((REFERENCES / "075-e18057-pubchem-full-source-fingerprint-2026-11-29.json").read_bytes())
    study = json.loads((REFERENCES / "075-native-candidate-objective-2026-11-29.json").read_bytes())
    constants = (NEURAL_SEAL, NEURAL_PREDICTIONS, NEURAL_RESULT, NEURAL_ROWS)
    symbols = {key: globals()[key] for key in ("NEURAL_SEAL", "NEURAL_PREDICTIONS", "NEURAL_RESULT",
                                              "NEURAL_ROWS", "WIDE_MODES", "PAIR_DA", "RRF_OFFSET",
                                              "FEATURE_BATCH", "STRICT_COUNT", "STRICT_DISTINCT")}
    symbols.update({key: getattr(control, key) for key in (
        "CASES", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS",
        "SEAL", "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "ARMS", "FULL_LIMIT",
        "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE")})
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    deps = [common["WHEEL"] + "/1"]
    if stage == "predict":
        pin_ok = lambda s: bool(re.fullmatch("[0-9a-f]{64}", s or ""))
        known = (nonh.PARENT_KERNEL, nonh.PARENT_DATASET)
        known_adaptations = (f"{nonh.OWNER}/{nonh.FIT_SLUG}/1", COLAB_ADAPT_DATASET)
        if (ref["status"] != "SCORED" or sha256(Path(objective.__file__).read_bytes()).hexdigest() != study["objective_source_sha256"]
                or parent_ref not in known or not pin_ok(parent_seal) or predict_ref or predict_seal
                or bool(adapted_ref) != bool(adapted_seal)
                or adapted_ref and (adapted_ref not in known_adaptations or not pin_ok(adapted_seal))):
            raise ValueError("Prediction needs the exact blind pool and fitted parent, with an optional sealed non-H fit")
        frozen = ref["prediction"]
        pins = dict(frozen["inputs"], blind_ref=BLIND, c34_all_ref=ref["predict_ref"], c34_all_seal=ref["prediction_pin"],
                    strict_bytes=frozen["source_file_sha256"], parent_ref=parent_ref, parent_pin=parent_seal,
                    train_pin=study["input_seals"]["train"]["seal_sha256"], adapted_ref=adapted_ref, adapted_pin=adapted_seal)
        mounts = [pins[key] for key in ("strict_ref", "cache_ref", "proposal_ref", "blind_ref", "c34_all_ref")]
        mounts.append(control.C34)
        (deps if parent_ref == nonh.PARENT_DATASET else mounts).append(parent_ref)
        if adapted_ref:
            (deps if adapted_ref == COLAB_ADAPT_DATASET else mounts).append(adapted_ref)
        symbols.update({key: getattr(full, key) for key in ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER",
                        "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
        symbols.update({key: getattr(objective, key) for key in ("PEAKS", "BINS", "BIN_WIDTH", "WIDTH", "FINGERPRINT", "OBJECTIVES")})
        symbols.update(CONTROL_SEAL=full.PREDICTION_SEAL, CONTROL_PREDICTIONS=full.PREDICTIONS,
                       PARENT_TRAIN=nonh.PARENT_TRAIN, PARENT_SEAL=nonh.PARENT_SEAL, ADAPT_SEAL=nonh.FIT_SEAL,
                       ADAPT_TRAIN=f"{nonh.OWNER}/{nonh.DATA_PREFIX}-train/1", ADAPT_ARMS=nonh.ARMS,
                       SHIFTS=run_path(str(HERE / "e180_precursor_transfer.py"))["SHIFTS"])
        from native_candidate_objective_nonh_pairs import energy_key
        methods = (full.DigestReader, control.frozen_inputs, control.original_stock, full.read_candidates,
                   objective.binned, objective.network, nonh.adaptation, energy_key, bind_blind, model_specs, neural_vectors,
                   mono_mass, encode_batch, top_unique, rank_windows, blend, predict)
        outputs = constants[:2]
        slug = SLUG + ("-adapt" if adapted_ref else "")
        version = 1 if adapted_ref else PARENT_VERSION
    else:
        permitted = {f"{nonh.OWNER}/{SLUG}/{PARENT_VERSION}", f"{nonh.OWNER}/{SLUG}-adapt/1"}
        if (any((parent_ref, parent_seal, adapted_ref, adapted_seal)) or predict_ref not in permitted
                or not re.fullmatch("[0-9a-f]{64}", predict_seal or "")):
            raise ValueError("Grade mounts the separately sealed predictions and labels only")
        stock = json.loads((REFERENCES / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
        pins = dict(predict_ref=predict_ref, predict_seal=predict_seal,
                    labels_ref=stock["selection"], labels_sha256=stock["labels_sha256"])
        mounts = [predict_ref, pins["labels_ref"]]
        methods = (control.first_rank, control.conservative, blend, metrics, grade)
        outputs = constants[2:]
        slug = ADAPTED_GRADE_SLUG if predict_ref.endswith("-adapt/1") else SLUG + "-score"
        version = 1
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    runtime = "\n\n".join((
        "import io,json,os,re,sys,subprocess\nfrom collections import Counter\nfrom functools import lru_cache\n"
        "from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in symbols.items()), helpers, identity,
        *(inspect.getsource(method) for method in methods), f"{stage}(out, {pins!r})",
    )) + "\n"
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{nonh.OWNER}/{slug}", title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    docker_image=common["IMAGE"], kernel_sources=mounts, competition_sources=[], dataset_sources=deps)
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(raw)
    return dict(ref=f"{metadata['id']}/{version}", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), kernel_sources=mounts, dataset_sources=deps,
                outputs=outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--parent-ref")
    parser.add_argument("--parent-seal")
    parser.add_argument("--adapted-ref")
    parser.add_argument("--adapted-seal")
    parser.add_argument("--predict-ref")
    parser.add_argument("--predict-seal")
    print(json.dumps(build(**vars(parser.parse_args()))))
