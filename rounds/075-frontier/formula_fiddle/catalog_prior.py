"""Audit a fixed COCONUT formula frequency vote on frozen anonymous ranks."""

import argparse
import base64
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from inspect import getsource
from io import TextIOWrapper
import json
from pathlib import Path
import re
from zipfile import ZipFile
import zlib


ROOT = Path(__file__).resolve().parents[3]
OWNER = "jiyujia"
SLUG = "enveda-075-formula-catalog-prior"
SOURCE = "enveda-075-coconut-2026-full-source"
SOURCE_RECEIPT = "e9838f712e24bf145eca56fb742e5a883d23e9a61f6e1ca0772c7fa745e111ce"
SIN = Path("/private/tmp/enveda-sinularia-author-score-1128/coverage-inputs")
ART = ROOT / "artifacts/075-frontier"
REF = ROOT / "data/references"
EXPECTED = {"whuf": 4, "sinularia": 3, "other_isolates": 2}
LABEL_PINS = {"whuf": "231c41f225a92d7b48ffdd214e97e043f7210c7059b308fe59aaf66cd79bad14",
              "other_isolates": "9b7e1d90bae2c30dd0c77381b5ff31d62098b4a835218827259333c9fc8abc97"}
ARMS = ("fragment", "mass_only", "catalog", "catalog_fragment")


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Changed frozen input {path.name}")
    return json.loads(raw)


def mounted(slug, file):
    path, = (p for p in Path("/kaggle/input").rglob(file) if slug in p.parts)
    return path


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return digest(path)


@lru_cache(maxsize=200_000)
def hill(text):
    tokens = re.findall(r"([A-Z][a-z]?)([1-9]\d*)?", text)
    if not tokens or "".join(a + k for a, k in tokens) != text or len({a for a, _ in tokens}) != len(tokens):
        return None
    parts = dict(tokens)
    leads = [a for a in ("C", "H") if "C" in parts and a in parts]
    return "".join(a + (parts[a] if parts[a] != "1" else "") for a in leads + sorted(parts.keys() - set(leads)))


def read_catalog():
    receipt_path = mounted(SOURCE, "coconut_2026_full_source_receipt.json")
    receipt = checked(receipt_path, SOURCE_RECEIPT)
    archive = receipt_path.with_name(receipt["filename"])
    if receipt["license"] != "CC0-1.0" or receipt["version"] != "2026-11" or digest(archive) != receipt["sha256"]:
        raise ValueError("COCONUT release changed")
    stats = Counter()
    keys_by_formula = defaultdict(set)
    entry_keys = set()
    csv.field_size_limit(64 * 1024 * 1024)
    with ZipFile(archive) as zipped:
        member = zipped.getinfo(receipt["csv_member"])
        if member.file_size != receipt["csv_bytes"] or f"{member.CRC:08x}" != receipt["csv_crc32"]:
            raise ValueError("COCONUT member changed")
        with zipped.open(member) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != receipt["columns"]:
                raise ValueError("COCONUT schema changed")
            for row in reader:
                stats["source_rows"] += 1
                if None in row or any(row[k] is None for k in ("formal_charge", "canonical_smiles", "standard_inchi_key", "molecular_formula")):
                    stats["malformed_rows"] += 1
                    continue
                key = row["standard_inchi_key"].strip()
                if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
                    entry_keys.add(key)
                else:
                    stats["unusable_key"] += 1
                    continue
                smiles = row["canonical_smiles"].strip()
                if row["formal_charge"].strip() not in {"0", "0.0"} or not smiles or "." in smiles:
                    stats["non_neutral_or_disconnected"] += 1
                    continue
                formula = hill(row["molecular_formula"].strip())
                if formula is None:
                    stats["unusable_formula"] += 1
                    continue
                stats["eligible_rows"] += 1
                keys_by_formula[formula].add(key[:14])
    if stats["source_rows"] < 1 or not keys_by_formula:
        raise ValueError("Empty formula inventory")
    frequency = {f: len(keys) for f, keys in keys_by_formula.items()}
    stats.update(unique_formulas=len(frequency), valid_source_full_keys=len(entry_keys),
                 unique_formula_connectivity_pairs=sum(frequency.values()))
    return frequency, sorted(entry_keys), dict(stats), receipt["sha256"]


def rank_cases(blind, frequency):
    output = {}
    for cohort, cases in blind.items():
        if len(cases) != EXPECTED[cohort]:
            raise ValueError("Frozen cohort size changed")
        output[cohort] = {}
        for qid, source in cases.items():
            if cohort == "sinularia":
                fragment_rows, mass_rows = source["source_fragment_model"], source["mass_only"]
            else:
                fragment_rows = mass_rows = source
            fragment = {hill(r["formula"]): r["rank"] for r in fragment_rows}
            mass_key = "rank" if cohort == "sinularia" else "mass_only_rank"
            mass = {hill(r["formula"]): r[mass_key] for r in mass_rows}
            if (not fragment or None in fragment or None in mass or len(fragment) != len(fragment_rows)
                    or len(mass) != len(mass_rows) or sorted(fragment.values()) != list(range(1, len(fragment) + 1))
                    or sorted(mass.values()) != list(range(1, len(mass) + 1))):
                raise ValueError(f"Malformed frozen formula ranks at {qid}")
            by_count = {f: frequency.get(f, 0) for f in fragment}
            catalog_order = sorted(fragment, key=lambda f: (-by_count[f], mass.get(f, 10**6), f))
            tied_rank = {}
            for i, f in enumerate(catalog_order, 1):
                tied_rank.setdefault(by_count[f], i)
            fused = sorted(fragment, key=lambda f: (-(1 / (2 + fragment[f]) + 1 / (2 + tied_rank[by_count[f]])),
                                                    fragment[f], mass.get(f, 10**6), f))
            output[cohort][qid] = {"fragment": sorted(fragment, key=fragment.get), "mass_only": sorted(mass, key=mass.get),
                                   "catalog": catalog_order, "catalog_fragment": fused, "counts": by_count}
    return output


def predict(blind, pins):
    out = Path("/kaggle/working")
    frequency, keys, stats, release_sha = read_catalog()
    output = rank_cases(blind, frequency)
    ranks_sha = emit(out / "catalog_formula_predictions.json", output)
    keys_path = out / "catalog_standard_keys.txt.gz"
    keys_path.write_bytes(gzip.compress(("\n".join(keys) + "\n").encode(), compresslevel=6, mtime=0))
    frequency_sha = emit(out / "catalog_formula_counts.json", frequency)
    emit(out / "catalog_formula_seal.json", {"status": "sealed", "cohorts": EXPECTED, "frozen_inputs": pins,
         "release_sha256": release_sha, "source_receipt_sha256": SOURCE_RECEIPT, "inventory": stats,
         "rank_sha256": ranks_sha, "keys_sha256": digest(keys_path), "counts_sha256": frequency_sha,
         "policy": "Equal RRF with offset 2 on original fragment rank and competition-tied catalog frequency rank. Frequency counts unique standard InChIKey connectivity per neutral single-component formula. No formulas dropped. Catalog-only frequency ties use prior mass rank, then formula. Each existing mass-only list is unchanged."})


def grade(labels, label_pins, seal_sha):
    out = Path("/kaggle/working")
    seal = checked(mounted(SLUG, "catalog_formula_seal.json"), seal_sha)
    prediction = checked(mounted(SLUG, "catalog_formula_predictions.json"), seal["rank_sha256"])
    table = checked(mounted(SLUG, "catalog_formula_counts.json"), seal["counts_sha256"])
    key_path = mounted(SLUG, "catalog_standard_keys.txt.gz")
    if seal["status"] != "sealed" or seal["cohorts"] != EXPECTED or digest(key_path) != seal["keys_sha256"]:
        raise ValueError("Blind output no longer matches the seal")
    label_keys = {v["key"] for cases in labels.values() for v in cases.values()}
    full_found, conn_found = set(), set()
    with gzip.open(key_path, "rt", encoding="ascii") as key_lines:
        for line in key_lines:
            key = line.rstrip()
            if key in label_keys:
                full_found.add(key)
            if any(k[:14] == key[:14] for k in label_keys):
                conn_found.add(key[:14])
    rows = []
    for cohort, cases in labels.items():
        if cases.keys() != prediction[cohort].keys() or len(cases) != EXPECTED[cohort]:
            raise ValueError("Exact independent label roster missing")
        for qid, target in cases.items():
            formula = hill(target["formula"])
            q = prediction[cohort][qid]
            if formula is None or any(q["counts"][f] != table.get(f, 0) for f in q["fragment"]):
                raise ValueError("Catalog counts or label formula invalid")
            row = {"cohort": cohort, "query_id": qid, "known_formula": formula, "source_formula_count": table.get(formula, 0),
                   "source_full_inchikey": target["key"] in full_found, "source_connectivity_key": target["key"][:14] in conn_found,
                   "shared_candidate_count": len(q["fragment"]), "mass_candidate_count": len(q["mass_only"])}
            for arm in ARMS:
                row[arm + "_rank"] = q[arm].index(formula) + 1 if formula in q[arm] else None
                row[arm + "_top"] = q[arm][0] if q[arm] else None
            rows.append(row)
    metrics = {}
    for cohort in (*EXPECTED, "all"):
        scoped = [r for r in rows if r["cohort"] == cohort or cohort == "all"]
        metrics[cohort] = {}
        for arm in ARMS:
            ranks = [x[arm + "_rank"] for x in scoped]
            metrics[cohort][arm] = {"present": sum(r is not None for r in ranks),
                                    "hits": {k: sum(r is not None and r <= k for r in ranks) for k in (1, 5, 25)},
                                    "mrr25": sum(1 / r for r in ranks if r is not None and r <= 25) / len(ranks)}
    emit(out / "catalog_formula_score.json", {"status": "scored", "seal_sha256": seal_sha, "independent_label_pins": label_pins,
         "metrics": metrics, "rows": rows, "scope": "Retrospective fixed comparator after formula misses were observed. Nine identities do not estimate leaderboard impact. Overlap uses published raw standard InChIKeys and is not a tautomer-normalized corpus exclusion. This evaluates formula rank only."})


def blind_inputs():
    paths = {"whuf": (ART / "whuf-four/blind", "formula_seal.json", "formula_ranks.json", "ranks_sha256", "c322aa7d7852c81669b9102e2e802244113071e67f1833289294f828b4ebf29e"),
             "other_isolates": (ART / "pure-isolates-2026/formula-output", "formula_seal.json", "formula_ranks.json", "ranks_sha256", "957ddec743b7c2a42e71429f601f07a39183319d57e7e05886c4b0e73beab391"),
             "sinularia": (SIN, "sinularia_formula_seal.json", "sinularia_formula_predictions.json", "prediction_sha256", "c64c779b19403520ab1d29b26a6e8ec3e9baf00abdc5f5763bb4cf317491e223")}
    data, pins = {}, {}
    for cohort, (folder, seal_name, rank_name, rank_field, pin) in paths.items():
        seal = checked(folder / seal_name, pin)
        data[cohort] = checked(folder / rank_name, seal[rank_field])
        pins[cohort] = {"seal_sha256": pin, "ranks_sha256": seal[rank_field]}
    return data, pins


def grade_inputs():
    whuf = checked(ART / "whuf-four/scoring/separate_scoring_labels.json", LABEL_PINS["whuf"])
    other = checked(ART / "pure-isolates-2026/independent-scoring/scoring_labels.json", LABEL_PINS["other_isolates"])
    path = REF / "075-sinularia-formula-and-coverage-2026-11-28.json"
    sin = json.loads(path.read_bytes())
    if sin["status"] != "SCORED" or sin["formula_seal_sha256"] != "c64c779b19403520ab1d29b26a6e8ec3e9baf00abdc5f5763bb4cf317491e223":
        raise ValueError("Expected independently graded Sinularia source")
    return {"whuf": {q: {"formula": v["normalized_formula"], "key": v["raw_key"]} for q, v in whuf.items()},
            "other_isolates": {q: {"formula": v["formula"], "key": v["author_full_inchikey"]} for q, v in other.items()},
            "sinularia": {v["query"]: {"formula": v["formula"], "key": v["raw_inchikey"]} for v in sin["result"]["labels"].values() if v["query"]}}, {**LABEL_PINS, "sinularia": digest(path)}


def build(stage, out, seal, version):
    if stage == "predict":
        args = blind_inputs()
        dependencies = [f"{OWNER}/{SOURCE}/1"]
        slug = SLUG
        functions = (checked, mounted, digest, emit, hill, read_catalog, rank_cases, predict)
    else:
        if not seal or not re.fullmatch("[0-9a-f]{64}", seal):
            raise ValueError("Grade only a completed version with an exact prediction seal")
        args = (*grade_inputs(), seal)
        dependencies = [f"{OWNER}/{SLUG}/{version}"]
        slug = SLUG + "-score"
        functions = (checked, mounted, digest, emit, hill, grade)
    const = "\n".join(f"{name} = {globals()[name]!r}" for name in ("SOURCE", "SOURCE_RECEIPT", "SLUG", "ARMS", "EXPECTED"))
    data = base64.b64encode(zlib.compress(json.dumps(args, allow_nan=False).encode(), 9)).decode()
    runtime = """import base64, csv, gzip, json, re, zlib
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
""" + const + "\n\n" + "\n\n".join(getsource(f) for f in functions)
    runtime += f"\n{stage}(*json.loads(zlib.decompress(base64.b64decode({data!r}))))\n"
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runtime)
    config = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": "run.py", "kernel_type": "script",
              "language": "python", "is_private": True, "enable_gpu": False, "enable_internet": False,
              "kernel_sources": dependencies, "dataset_sources": [], "competition_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("predict", "grade"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seal")
    ap.add_argument("--version", type=int, default=1)
    build(**vars(ap.parse_args()))
