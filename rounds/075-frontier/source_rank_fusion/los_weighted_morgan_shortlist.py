"""Label-free E18057 weighted-Morgan candidate routing and C34 control audit."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from heapq import heappush, heapreplace
from inspect import getsource
from itertools import islice
import json
from pathlib import Path
from runpy import run_path

from los_blind_formula_probe import ARMS, E180_PINS, PROPOSAL_FILE, PROPOSAL_SEAL
from los_e18057_fpnet_cache import ARRAY, ASSETS, BIT_PIN, C34, C34_LISTS, C34_SEAL, N_BITS, OWNER, QUERY_PIN, SEAL


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-e18057-morgan-shortlist"
MORGAN_BITS = 4096
BUDGET = 1000
BATCH = 2048
THREADS = 3
PROTOCOL = (
    "Score native radius-2 4096-bit nonchiral Morgan fingerprints against the matching continuous "
    "coordinates of the frozen native C34 FPNet vector. Keep formula arms separate. In each arm "
    "allocate one candidate per available formula per turn, following frozen proposed formula order; "
    "redistribute unused slots over formulas with candidates. Within a formula a larger dot product "
    "wins and a smaller source ordinal breaks ties. Return selected rows in weighted-score order. "
    "Candidate encodings remain literal; C34 full fingerprints and competition identities are downstream."
)


def stream_rows(path):
    """Read exact-formula candidates as ordered source_ordinal, formula, smiles TSV or TSV.gz."""
    open_text = gzip.open if path.suffix == ".gz" else open
    with open_text(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["source_ordinal", "formula", "smiles"]:
            raise ValueError("Expected source_ordinal, formula, smiles in an exact-formula TSV")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed candidate row")
            yield int(row["source_ordinal"]), row["formula"], row["smiles"]


def selected_weights(logits, raw_bits):
    import numpy as np

    if (logits.ndim != 2 or logits.dtype != np.float32 or raw_bits.shape != (logits.shape[1],)
            or not np.issubdtype(raw_bits.dtype, np.integer) or np.any(raw_bits < 0)
            or len(np.unique(raw_bits)) != len(raw_bits) or not np.isfinite(logits).all()):
        raise ValueError("Unbound or invalid FPNet coordinate matrix")
    coarse = raw_bits < MORGAN_BITS
    if not coarse.any():
        raise ValueError("The native scorer must include Morgan coordinates")
    weights = np.zeros((len(logits), MORGAN_BITS), dtype=np.float32)
    weights[:, raw_bits[coarse]] = logits[:, coarse]
    return weights


def sparse_scores(fingerprints, weights):
    """Return query×fingerprint weighted dot products, including signed weights."""
    import numpy as np

    on_bits = [tuple(f.GetOnBits()) for f in fingerprints]
    offsets = np.cumsum([0] + list(map(len, on_bits)), dtype=np.intp)
    flattened = np.fromiter((i for row in on_bits for i in row), dtype=np.intp, count=int(offsets[-1]))
    active = offsets[1:] > offsets[:-1]
    result = np.zeros((len(weights), len(on_bits)), dtype=np.float32)
    if active.any():
        result[:, active] = np.add.reduceat(weights[:, flattened], offsets[:-1][active], axis=1)
    return result


def keep_candidate(heap, kept, encoding, score, ordinal, limit):
    if encoding in kept:
        return False
    candidate = (score, -ordinal, encoding)
    if len(heap) < limit:
        heappush(heap, candidate)
    elif candidate > heap[0]:
        _, _, removed = heapreplace(heap, candidate)
        kept.remove(removed)
    else:
        return False
    kept.add(encoding)
    return True


def allocate(heaps, formulas, limit):
    """Interleave available formula ranks and return selected rows in score order."""
    from heapq import heappop

    queues = [sorted(heaps[f], reverse=True) for f in formulas if heaps.get(f)]
    active = [(0, i) for i in range(len(queues))]
    chosen = []
    while active and len(chosen) < limit:
        place, i = heappop(active)
        pool = queues[i]
        score, negative_ordinal, encoding, formula = pool[place]
        chosen.append((score, negative_ordinal, encoding, formula))
        if place + 1 < len(pool):
            heappush(active, (place + 1, i))
    return [dict(formula=f, smiles=s, source_ordinal=-ord_, morgan_score=score)
            for score, ord_, s, f in sorted(chosen, reverse=True)]


def shortlist(rows, proposals, query_ids, logits, raw_bits, limit=BUDGET, batch=BATCH, threads=THREADS):
    from time import monotonic

    import numpy as np
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected pinned RDKit 2026.03.3")
    if limit < 1 or batch < 1 or threads < 1 or set(proposals) != set(query_ids) or len(proposals) != len(query_ids):
        raise ValueError("Invalid bounded shortlist or query roster")
    weights = selected_weights(logits, raw_bits)
    if len(weights) != len(query_ids):
        raise ValueError("One FPNet vector is required per sealed query")
    routes = defaultdict(list)
    for i, query_id in enumerate(query_ids):
        arms = proposals[query_id]
        if set(arms) != set(ARMS) or any(len(fs) > 5 or len(set(fs)) != len(fs) for fs in arms.values()):
            raise ValueError("Unexpected blind formula arms")
        for formula in sorted({f for formulas in arms.values() for f in formulas}):
            routes[formula].append(i)
    route_weights = {f: weights[np.asarray(i, dtype=np.intp)] for f, i in routes.items()}
    generator = GetMorganGenerator(radius=2, fpSize=MORGAN_BITS, includeChirality=False)
    heaps, kept = defaultdict(list), defaultdict(set)
    last = 0
    stats = Counter()
    timing = Counter()
    started = monotonic()
    source = iter(rows)
    while records := list(islice(source, batch)):
        grouped = defaultdict(list)
        t = monotonic()
        structures = {}
        for ordinal, formula, encoding in records:
            if type(ordinal) is not int or ordinal <= last or not encoding:
                raise ValueError("Candidate source ordinals must increase and encodings must be nonempty")
            last = ordinal
            stats["input_rows"] += 1
            if formula not in routes:
                stats["nonproposed_formula"] += 1
                continue
            if encoding not in structures:
                mol = Chem.MolFromSmiles(encoding)
                structures[encoding] = (mol, CalcMolFormula(mol)) if mol is not None else (None, "")
            mol, derived = structures[encoding]
            if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                stats["invalid_charged_or_disconnected"] += 1
            elif derived != formula:
                stats["formula_disagreement"] += 1
            elif any(atom.GetIsotope() for atom in mol.GetAtoms()):
                stats["isotopic_requires_exact_mass_route"] += 1
            else:
                grouped[formula].append((ordinal, encoding))
                stats["eligible_rows"] += 1
        timing["rdkit_validation_seconds"] += monotonic() - t
        t = monotonic()
        needed = list(dict.fromkeys(s for members in grouped.values() for _, s in members))
        fps = dict(zip(needed, generator.GetFingerprints(tuple(structures[s][0] for s in needed), numThreads=threads),
                       strict=True)) if needed else {}
        stats["computed_fingerprints"] += len(fps)
        timing["fingerprint_seconds"] += monotonic() - t
        t = monotonic()
        for f, members in grouped.items():
            computed = sparse_scores([fps[s] for _, s in members], route_weights[f])
            for query_index, scores in zip(routes[f], computed, strict=True):
                key = (query_index, f)
                heap, selected = heaps[key], kept[key]
                for (ordinal, encoding), score in zip(members, scores, strict=True):
                    keep_candidate(heap, selected, encoding, float(score), ordinal, limit)
            stats["weighted_dots"] += len(members) * len(routes[f])
        timing["dot_and_heap_seconds"] += monotonic() - t
    slates = {}
    for i, query_id in enumerate(query_ids):
        arms = proposals[query_id]
        candidates = {f: [(*r, f) for r in heaps[i, f]] for f in {f for fs in arms.values() for f in fs}}
        slates[query_id] = {arm: allocate(candidates, fs, limit) for arm, fs in arms.items()}
    return slates, dict(stats=dict(stats), phase_seconds=dict(timing), elapsed_seconds=monotonic() - started,
                        capacity_per_query_formula=limit, formula_routes=len(routes),
                        last_source_ordinal=last, batch_size=batch, rdkit_threads=threads)


def frozen_inputs(pins):
    import numpy as np

    cache_path = mounted(pins["cache_ref"].split("/")[1], SEAL)
    cache = checked(cache_path, pins["cache"])
    array = cache_path.with_name(ARRAY)
    if (cache["status"] != "sealed" or cache["cases"] != 57 or cache["scans"] != 201
            or cache["source"]["query_sha256"] != QUERY_PIN or cache["source"]["archive_seal_sha256"] != C34_SEAL
            or cache["source"]["ordered_bits_sha256"] != BIT_PIN or digest(array) != cache["logits_sha256"]):
        raise ValueError("The three-model FPNet cache does not bind the frozen E18057 archive")
    with np.load(array, allow_pickle=False) as matrix:
        ids, logits, bits, masses = (matrix[k] for k in ("molecule_id", "logits", "selected_raw_bits", "target_mass"))
    ids = ids.tolist()
    if (logits.shape != (57, N_BITS) or masses.shape != (57,) or len(ids) != len(set(ids)) or len(ids) != 57
            or not np.isfinite(masses).all() or not (masses > 0).all()):
        raise ValueError("Invalid E18057 model dimension, query roster or neutral mass cache")
    proposal_path = mounted(pins["proposal_ref"].split("/")[1], PROPOSAL_SEAL)
    published = checked(proposal_path, pins["proposal"])
    proposals = checked(proposal_path.with_name(PROPOSAL_FILE), published["proposal_sha256"])["per_query"]
    if (published["status"] != "sealed" or published["cases"] != len(ids)
            or set(ids) != set(proposals) or published["inputs"] != E180_PINS):
        raise ValueError("Published formula predictions and spectra have different frozen rosters")
    return ids, logits, bits, masses, proposals, cache


def rank_stream(out, pins):
    from time import monotonic

    from rdkit import RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    member = mounted(pins["candidate_ref"].split("/")[1], pins["candidate_file"])
    if digest(member) != pins["candidate_sha256"]:
        raise ValueError("Exact-formula stream differs from its sealed bytes")
    ranked, runtime = shortlist(stream_rows(member), proposals, ids, logits, bits)
    if not runtime["stats"].get("input_rows"):
        raise ValueError("Exact-formula stream is empty")
    slate_sha = emit(out / "e18057_morgan_shortlists.json", ranked)
    result = dict(status="sealed", cases=len(ids), inputs=pins, cache_array_sha256=cache["logits_sha256"],
                  shortlist_sha256=slate_sha, shortlisted_by_arm={a: sum(len(r[a]) for r in ranked.values()) for a in ARMS},
                  clocks=runtime, rdkit=rdBase.rdkitVersion, wall_seconds=monotonic()-started, policy=PROTOCOL)
    emit(out / "e18057_morgan_shortlist_seal.json", result)
    print(json.dumps({k: result[k] for k in ("status", "shortlisted_by_arm", "clocks", "wall_seconds")}), flush=True)


def audit(out, pins):
    import sys
    from time import monotonic

    import numpy as np
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    weight = selected_weights(logits, bits)
    source_path = mounted(C34.split("/")[1], "e180_confirm_seal.json")
    source = checked(source_path, C34_SEAL)
    if source["status"] != "sealed" or source["blind_manifest_sha256"] != E180_PINS["query_manifest"]:
        raise ValueError("C34 native candidate archive binding differs")
    archive = checked(source_path.with_name("pc_lists.json"), C34_LISTS)
    if set(ids) != set(archive):
        raise ValueError("Published C34 controls have different frozen rosters")
    originals = {}
    for mid in ids:
        c34 = archive[mid]
        if (len(c34["pc"]) > 25 or len(c34["pc_keys"]) != len(c34["pc"])
                or set(c34["pc_keys"]) != set(c34["promotion_evidence"])):
            raise ValueError("Unexpected C34 control candidate accounting")
        originals[mid] = [(s, c34["promotion_evidence"][k]) for k, s in zip(c34["pc_keys"], c34["pc"], strict=True)]
    literals = sorted({s for rows in originals.values() for s, _ in rows})
    structure = {s: Chem.MolFromSmiles(s) for s in literals}
    if any(mol is None for mol in structure.values()):
        raise ValueError("Native C34 control contains an invalid encoding")
    formulas = {s: CalcMolFormula(mol) for s, mol in structure.items()}
    rows = [(i, formulas[s], s) for i, s in enumerate(literals, 1)]
    slates, runtime = shortlist(rows, proposals, ids, logits, bits)
    generator = GetMorganGenerator(radius=2, fpSize=MORGAN_BITS, includeChirality=False)
    fingerprints = dict(zip(literals, generator.GetFingerprints(tuple(structure.values()), numThreads=THREADS), strict=True))
    module_root = tuple(p.parent.parent for p in Path("/kaggle/input").rglob("chem.py")
                        if ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts and p.parent.name == "casmi")
    code, = module_root
    path = code / "casmi/chem.py"
    chem_pin = cache["source"]["runtime_source_sha256"]["chem.py"]
    if digest(path) != chem_pin or rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Original C34 full feature function differs")
    sys.path.insert(0, str(code))
    from casmi import chem

    raw_features = {s: chem.raw_fingerprint(s) for s in literals}
    selected = bits < MORGAN_BITS
    raw_morgan = bits[selected]
    differences, raw_differences, raw_layout_bits = [], [], 0
    for i, mid in enumerate(ids):
        if float(masses[i]) != archive[mid]["target"]:
            raise ValueError("Frozen C34 neutral mass changed")
        candidates = originals[mid]
        if not candidates:
            continue
        sparse = sparse_scores([fingerprints[s] for s, _ in candidates], weight[i:i+1])[0]
        for j, (literal, record) in enumerate(candidates):
            raw = raw_features[literal]
            if record["smiles"] != literal or raw is None or len(raw) != chem.FP_RAW_BITS:
                raise ValueError("Unable to bind the native full C34 fingerprint reference")
            dense = generator.GetFingerprintAsNumPy(structure[literal])[raw_morgan].astype(np.float32)
            reference = float(dense @ logits[i, selected])
            differences.append(abs(float(sparse[j]) - reference))
            raw_layout_bits += int(np.count_nonzero(dense != raw[raw_morgan]))
            raw_differences.append(abs(float(raw[bits].astype(np.float32) @ logits[i]) - record["raw_fz"]))
    if not differences or not np.isfinite(differences).all() or not np.isfinite(raw_differences).all():
        raise ValueError("No finite shared E18057 control scores")
    def report(values):
        return dict(mean=float(np.mean(values)), p95=float(np.quantile(values, .95)), maximum=max(values))
    slate_sha = emit(out / "e18057_morgan_control_shortlists.json", slates)
    result = dict(status="audited", cases=len(ids), distinct_c34_literals=len(literals), c34_pairs=len(differences),
                  candidate_source_scope="Union of archived public C34 literal proposals; routing controls only.",
                  original_coarse_scores_available=False,
                  coarse_sparse_vs_native_dense_recompute_abs=report(differences),
                  full_score_vs_archived_c34_raw_fz_abs=report(raw_differences),
                  differing_morgan_bits_vs_original_full_fp=raw_layout_bits,
                  shortlist_sha256=slate_sha, inputs=pins, cache_array_sha256=cache["logits_sha256"],
                  shortlisted_by_arm={a: sum(len(r[a]) for r in slates.values()) for a in ARMS},
                  chemistry_source_sha256=chem_pin, clocks=runtime, rdkit=rdBase.rdkitVersion,
                  wall_seconds=monotonic()-started, policy=PROTOCOL)
    emit(out / "e18057_morgan_control_result.json", result)
    print(json.dumps({k: result[k] for k in ("status", "c34_pairs", "coarse_sparse_vs_native_dense_recompute_abs",
                      "full_score_vs_archived_c34_raw_fz_abs", "differing_morgan_bits_vs_original_full_fp")}), flush=True)


def build(out, cache_ref=None, cache_pin=None, candidate_ref=None, candidate_file=None, candidate_sha256=None):
    import re

    from real_trace_build import functions

    refs = ROOT / "data/references"
    blind = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    if blind["status"] != "MEASURED" or blind["proposal_status"] != "COMPLETE":
        raise ValueError("Require the verified blind formula proposal")
    if cache_ref is None:
        cache = json.loads((refs / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
        if cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE":
            raise ValueError("Wait for the three-FPNet E18057 prediction seal")
        cache_ref, cache_pin = cache["cache"], cache["seal_sha256"]
    parts = cache_ref.split("/")
    if (len(parts) != 3 or parts[:2] != [OWNER, "enveda-075-e18057-c34-query-cache"] or not parts[2].isdigit()
            or not cache_pin or len(cache_pin) != 64 or any(c not in "0123456789abcdef" for c in cache_pin)):
        raise ValueError("Require the exact released cache version and SHA-256")
    pins = dict(cache_ref=cache_ref, cache=cache_pin, proposal_ref=blind["proposal"],
                proposal=blind["proposal_seal_sha256"], c34=C34_SEAL)
    stream = any((candidate_ref, candidate_file, candidate_sha256))
    if stream:
        if (not re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", candidate_ref or "")
                or not re.fullmatch(r"[\w.-]+\.tsv(?:\.gz)?", candidate_file or "")
                or not re.fullmatch(r"[0-9a-f]{64}", candidate_sha256 or "")):
            raise ValueError("Bind an exact versioned candidate kernel, TSV member and SHA-256")
        pins.update(candidate_ref=candidate_ref, candidate_file=candidate_file, candidate_sha256=candidate_sha256)
    slug = SLUG + ("-stream" if stream else "")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("ARMS", "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "ARRAY", "ASSETS", "BIT_PIN", "C34",
             "C34_LISTS", "C34_SEAL", "N_BITS", "QUERY_PIN", "SEAL", "MORGAN_BITS", "BUDGET", "BATCH", "THREADS", "PROTOCOL")
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    shared = (selected_weights, sparse_scores, keep_candidate, allocate, shortlist, frozen_inputs)
    methods = "\n\n".join(map(getsource, (*shared, stream_rows, rank_stream) if stream else (*shared, audit)))
    target = "rank_stream" if stream else "audit"
    script = f"""import json,subprocess,sys
from collections import Counter,defaultdict
import csv,gzip
from hashlib import sha256
from heapq import heappush,heapreplace
from itertools import islice
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
{constants}
{helpers}
{methods}
{target}(Path('/kaggle/working'),{pins!r})
"""
    compile(script, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(script)
    config = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                  is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                  kernel_sources=[cache_ref, pins["proposal_ref"], candidate_ref if stream else C34],
                  dataset_sources=[common["WHEEL"]] if stream else [ASSETS, common["WHEEL"]],
                  competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")
    return sha256(script.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cache-ref")
    cli.add_argument("--cache-pin")
    cli.add_argument("--candidate-ref")
    cli.add_argument("--candidate-file")
    cli.add_argument("--candidate-sha256")
    print(build(**vars(cli.parse_args())))
