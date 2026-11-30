"""Keep identity curation, paired APEX retrieval, and independent grading separate."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

OUTPUT = Path("/kaggle/working")
DATASET = "zenotof-steroid-library"
TRAIN = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
SLUG = "enveda-075-zenotof-riken"
SOURCE_HASH = "f3f8cadcde6b583d9e389bbf11fabb63e74c0ff2e9266544085149ae3c08c0ed"
PINS = {
    "ext_meta.parquet": "617e14729dfb7eeca9ea4c4f27d4d7616b280d218ea281ba139ec09bbeb04de6",
    "ext_mz.npy": "ff0e5fd070320793721b3c2457e9f4e76ad42115f5d53730195021671b7be481",
    "ext_in.npy": "a47fe1d8f270d73eae9ca2d3e59eb618d55a8c1a3801ea1b7abd797c2caa61eb",
    "spectra.parquet": "6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477",
}


def write(name, obj):
    blob = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()
    (OUTPUT / name).write_bytes(blob)
    return sha256(blob).hexdigest()


def locate(name, slug):
    f, = [p for p in Path("/kaggle/input").rglob(name) if slug.lower() in map(str.lower, p.parts)]
    return f


def read(path, want):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != want:
        raise ValueError("Changed sealed input: " + path.name)
    return json.loads(blob)


def digest(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def curate():
    import pyarrow.dataset as ds
    from rdkit import RDLogger
    from audit_origin import parse_library
    from c39_request_cache import identity_function
    from riken import analyzer, copy, describe, norm, peaks, replication_queries, scaffold

    RDLogger.DisableLog("rdApp.*")
    train = locate("train.parquet", "enveda-casmi26-molecule-id-mass-spectra")
    if digest(train) != TRAIN:
        raise ValueError("Unexpected authorized competition archive bytes")
    measured, src = parse_library(DATASET.upper(), 949, identity_function())
    if len(measured) != 498 or src["sha256"] != SOURCE_HASH or {r["adduct"] for r in measured} != {"[M+H]+"}:
        raise ValueError("Unexpected ZenoTOF CID tranche")
    standard_keys = {describe(r["smiles"])[0] for r in measured}
    if len(standard_keys) != 43:
        raise ValueError("Unexpected CID identity roster")
    grouped, original, main_scaffolds, family, inventory = replication_queries(train)
    if family != "FT" or len(grouped) != 619 or sum(map(len, grouped.values())) != 2293:
        raise ValueError("The frozen independent replication cohort changed")
    # Keep every fixed query. Also cover the complete FT spectrum population where
    # adding the new reference library could change retrieval, selected by precursor only.
    centers = np.sort([row["observed_mz"] for row in measured])
    dataset = ds.dataset(train, format="parquet")
    filt = ds.field("ingest_lib") == "riken"
    cols = ["normalized_smiles", "instrument_type", "adduct", "precursor_mz", "ionization_mode",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_orig", "collision_energy_orig_units"]
    extras = defaultdict(list)
    labels = {q: {"key": value[0], "scaffold": main_scaffolds[q]} for q, value in original.items()}
    observed_riken = set()
    for batch in dataset.to_batches(filter=filt, columns=cols, batch_size=4096):
        for row in batch.to_pylist():
            if analyzer(row["instrument_type"]) != family or not row["normalized_smiles"]:
                continue
            info = describe(row["normalized_smiles"])
            if info is None:
                continue
            key = info[0]
            if key in standard_keys:
                observed_riken.add(key)
            mass = row["precursor_mz"]
            mode = 1 if "pos" in norm(row["ionization_mode"]) else -1
            if not mass or mode != 1:
                continue
            tol = mass * 1e-5 + .002
            if np.searchsorted(centers, mass-tol, "left") == np.searchsorted(centers, mass+tol, "right"):
                continue
            spectrum = peaks(row, True)
            if spectrum is None:
                continue
            q = sha256(("library-riken-replication/" + key).encode()).hexdigest()[:20]
            energy = (str(row["collision_energy_orig"]), str(row["collision_energy_orig_units"]))
            extras[q].append((float(mass), row["adduct"], spectrum, energy))
            labels[q] = {"key": key, "scaffold": scaffold(row["normalized_smiles"])}
    queries = {}
    for q, rows in grouped.items():
        queries[q] = {"fixed": [[mass, 1 if ad == "[M+H]+" else -1, ad, s[0].tolist(), (s[1]**2).tolist()]
                                for ad, mass, s in rows], "window": []}
    for q, entries in extras.items():
        by_energy = defaultdict(list)
        for item in sorted(entries, key=lambda s: (s[3], s[2][4])):
            by_energy[item[3]].append(item)
        used = []
        for i in range(max(map(len, by_energy.values()))):
            for bins in by_energy.values():
                if i < len(bins) and all(not copy(bins[i][2], other[2]) for other in used):
                    used.append(bins[i])
                if len(used) >= 3:
                    break
            if len(used) >= 3:
                break
        counts = queries.setdefault(q, {"fixed": [], "window": []})
        counts["window"] = [[m, 1, a, s[0].tolist(), (s[1]**2).tolist()] for m, a, s, _ in used]
    refs = [{"accession": r["accession"], "smiles": r["smiles"], "mass": r["observed_mz"], "peaks": r["peaks"]}
            for r in measured]
    write("curation.json", {
        "status": "sealed", "riken_family": family, "queries_sha": write("queries.json", queries),
        "labels_sha": write("labels.json", labels), "measured_sha": write("zenotof_cid.json", refs),
        "source": src, "fixed_molecules": len(grouped), "fixed_spectra": inventory["distinct_scans"],
        "window_molecules": len(extras), "window_spectra": sum(len(row["window"]) for row in queries.values()),
        "cid_identities": 43, "riken_ft_cid_identity_overlap": len(observed_riken),
        "fixed_cid_identity_overlap": sum(labels[q]["key"] in standard_keys for q in grouped),
        "window_cid_identity_overlap": sum(labels[q]["key"] in standard_keys for q in extras),
        "window_policy": "All independent RIKEN FT positive acquisition queries within an APEX precursor window of any CID standard. Same identities may appear in the fixed and targeted strata, reported separately.",
    })


def predict(curation_sha):
    from apex_original import references, calc_cosine, _ADD
    from riken import describe
    from audit_origin import normalize, near_peaks, near_duplicate
    from rdkit import RDLogger
    from functools import lru_cache
    RDLogger.DisableLog("rdApp.*")
    root = locate("curation.json", f"{SLUG}-curate").parent
    seal = read(root / "curation.json", curation_sha)
    queries = read(root / "queries.json", seal["queries_sha"])
    newer = read(root / "zenotof_cid.json", seal["measured_sha"])
    for n, want in PINS.items():
        bank = "casmi26-extlib-gnps-full" if n.startswith("ext_") else "casmi-2026-spectral-library-massbankharmonized"
        if digest(locate(n, bank)) != want:
            raise ValueError("Original APEX input differs: " + n)
    baseline, excluded = references()
    augmented = list(baseline)
    for ref in newer:
        x, w = np.asarray(ref["peaks"]).T
        augmented.append((1, ref["mass"], x, w, ref["smiles"], "ZenoTOF", ref["accession"]))
    ordered = sorted(augmented, key=lambda r: r[1])
    masses = np.asarray([r[1] for r in ordered])

    @lru_cache(maxsize=20000)
    def core(index):
        _, mass, mz, intensity, _, bank, _ = ordered[index]
        raw = np.square(intensity) if bank == "A" else intensity
        return near_peaks(*normalize(mz, raw), mass)

    output = {}
    for q, strata in queries.items():
        output[q] = {}
        for kind, specs in strata.items():
            if not specs:
                continue
            nm = [p+_ADD[a] for p, _, a, _, _ in specs if a in _ADD and p > 0]
            neutral = float(np.median(nm)) if nm else None
            best = {"old": (0., None), "add": (0., None), "new_only": (0., None)}
            copies = Counter()
            query_cores = [(mode, near_peaks(*normalize(mz, it), p)) for p, mode, _, mz, it in specs]
            for p, mode, _, mz, it in specs:
                tol = p*1e-5+.002
                start = np.searchsorted(masses, p-tol, side="left")
                stop = np.searchsorted(masses, p+tol, side="right")
                qm, qi = np.asarray(mz), np.asarray(it)
                for i in range(start, stop):
                    rmode, _, x, w, smiles, bank, access = ordered[i]
                    if mode != rmode:
                        continue
                    if any(m == mode and near_duplicate(qs, core(i)) for m, qs in query_cores):
                        copies[bank] += 1
                        continue
                    cosine, peaks = calc_cosine(qm, qi, x, w)
                    view = "new_only" if bank == "ZenoTOF" else "old"
                    if peaks >= 4:
                        item = float(cosine), (smiles, bank, access, int(peaks))
                        for scheme in (view, "add"):
                            if cosine > best[scheme][0]:
                                best[scheme] = item
            def as_out(value):
                cosine, source = value
                if not source:
                    return None
                s, bank, access, peaks = source
                identity = describe(s)
                outcome = "no_promotion"
                if identity and cosine >= .72:
                    mass_ok = neutral is None or abs(identity[2] - neutral) <= max(.003, 1e-5*neutral)
                    outcome = ("rank1" if cosine >= .80 else "rank2") if mass_ok else "mass_veto"
                return dict(cosine=cosine, identity=identity[0] if identity else None, bank=bank,
                            accession=access, peaks=peaks, disposition=outcome)
            output[q][kind] = {k: as_out(v) for k, v in best.items()}
            output[q][kind]["near_copy_rejections"] = dict(copies)
    write("prediction_seal.json", dict(status="sealed", curation_sha=curation_sha, labels_sha=seal["labels_sha"],
                                      prediction_sha=write("predictions.json", output),
                                      comparator_counts=Counter(r[5] for r in baseline),
                                      source_exclusion=excluded, paired_queries=len(output),
                                      note="APEX branch winners and actionable rank tier. Existing pipeline lib_max/position unavailable in this cohort; the score is for external-library decisions alone."))


def grade(prediction_sha):
    pred_path = locate("prediction_seal.json", f"{SLUG}-predict")
    seal = read(pred_path, prediction_sha)
    predictions = read(pred_path.parent/"predictions.json", seal["prediction_sha"])
    path = locate("curation.json", f"{SLUG}-curate")
    cur = read(path, seal["curation_sha"])
    labels = read(path.parent/"labels.json", seal["labels_sha"])
    if set(predictions) != set(labels):
        raise ValueError("Prediction and independent truth rosters disagree")
    entries = {}
    for group in ("fixed", "window"):
        counts, strata = Counter(), defaultdict(list)
        rows = []
        for q, arms in predictions.items():
            if group not in arms:
                continue
            truth = labels[q]["key"]
            entry = {"query": q}
            value = {}
            for key in ("old", "add", "new_only"):
                arm = arms[group][key]
                matches = bool(arm and arm["identity"] == truth)
                rank = (1 if arm["disposition"] == "rank1" else 2 if arm["disposition"] == "rank2" else 0) if arm else 0
                value[key] = matches/rank if rank else 0.
                counts[key+"_rank1_correct"] += int(matches and rank==1)
                counts[key+"_rank1_wrong"] += int(not matches and rank==1)
                counts[key+"_rank2_correct"] += int(matches and rank==2)
                counts[key+"_mass_veto"] += int(bool(arm and arm["disposition"]=="mass_veto"))
                entry[key] = dict(**arm, correct=matches) if arm else None
            counts["z_winner"] += int(bool(entry["add"] and entry["add"]["bank"] == "ZenoTOF"))
            counts["rank1_gained"] += int(value["old"]!=1 and value["add"]==1)
            counts["rank1_lost"] += int(value["old"]==1 and value["add"]!=1)
            entry["rr"] = value
            rows.append(entry)
            strata[labels[q]["scaffold"]].append(value["add"]-value["old"])
        counts["identities"] = len(rows)
        arm_mrrs = {k: sum(row["rr"][k] for row in rows)/len(rows) if rows else None
                    for k in ("old", "add", "new_only")}
        n = len(strata)
        ci = None
        if n:
            rng = np.random.default_rng(20261128)
            sizes = np.array([len(s) for s in strata.values()])
            sums = np.array([sum(s) for s in strata.values()])
            idx = rng.integers(0,n,(4000,n))
            ci = np.quantile(sums[idx].sum(1)/sizes[idx].sum(1),[.025,.975]).tolist()
        entries[group] = dict(counts=counts, branch_rr=arm_mrrs, paired_scaffold_ci95=ci,
                              rows_sha=write(f"zenotof_riken_{group}_rows.json", rows))
    write("zenotof_riken_result.json", dict(status="scored", curation=cur, prediction=seal,
                                           scope="Paired, independently acquired reference retrieval. Branch reciprocal rank describes the external promotion itself, not competition MRR.",
                                           strata=entries))
