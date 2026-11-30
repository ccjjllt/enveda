"""Freeze the archived C34 first-formula COCONUT pools for protonated E180 scans."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_formula_index import COLUMNS, PARQUET, SEAL, SLUG as INDEX, lookup_raw, official_structure_pool
from catalog_np234_pool import LABELS as NP234
from catalog_prior import OWNER, ROOT, checked, digest, emit, hill, mounted
from catalog_prior_whuf import PINS as WHUF_PINS
from score_e180 import BASE, COMPACT, RESERVE, PINS as ORIGINAL_PINS


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e180121-catalog-pool"
STEM = "e180121_catalog_pool"
BLIND = "jiyujia/enveda-075-e180-full-blind-input/1"
MANIFEST = "b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4"
QUERY = "6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b"
CASES, SCANS = 121, 299
ENERGY_COUNTS = {20.0: 65, 40.0: 120, 60.0: 114}
WHUF = "whuf_labels.json"
WHUF_PIN = WHUF_PINS[WHUF]
PINS = {name: ORIGINAL_PINS[name] for name in
        ("pc_lists.json", "e180_fresh_d3_panel.parquet", "e180_scan_pipeline_queries_ce.parquet")}
PROTOCOL = (
    "Use the first distinct neutral Hill formula in the frozen C34 scan-derived PubChem list. "
    "Retrieve all structures for that formula from the verified COCONUT index. Keep each official "
    "identity and its literal variants, including candidates outside any later model shortlist. "
    "Choose one recorded single-eV protonated timsTOF acquisition per molecule, closest to 40 eV "
    "with opaque spectrum-ID tie-break. No reference structure or label is available during pool freeze."
)


def blind_query():
    path = mounted(BLIND.split("/")[1], "e180_blind_input.json")
    manifest = checked(path, MANIFEST)
    queries = path.with_name("test.parquet")
    if (manifest["molecules"], manifest["spectra"], manifest["sha256"]["test.parquet"], digest(queries)) != (
            CASES, SCANS, QUERY, QUERY):
        raise ValueError("The frozen protonated E180 acquisitions changed")
    return queries


def extract(out, index_pin, index_file_pin):
    from collections import Counter, defaultdict
    import math
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    start = monotonic()
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("The official identity runtime is required")
    index_path = mounted(INDEX, SEAL)
    index = checked(index_path, index_pin)
    index_file = index_path.with_name(PARQUET)
    if (index["status"], index["source_release"], index["license"], index["digest"], digest(index_file)) != (
            "sealed", "2026-11", "CC0-1.0", index_file_pin, index_file_pin):
        raise ValueError("The verified COCONUT index changed")
    proposals = checked(mounted(BASE.split("/")[1], "pc_lists.json"), PINS["pc_lists.json"])
    columns = ("molecule_id", "spectrum_id", "adduct", "precursor_mz", "instrument_type",
               "collision_energy_orig", "collision_energy_orig_units", "collision_energy_ev", "ms2_mzs")
    rows = pq.read_table(blind_query(), columns=list(columns)).to_pylist()
    spectra, energies = defaultdict(list), Counter()
    for r in rows:
        obs = r["collision_energy_ev"]
        if (r["adduct"] != "[M+H]+" or r["instrument_type"] != "timsTOF"
                or not 1.007276466621 < r["precursor_mz"] < math.inf
                or r["collision_energy_orig_units"] != "eV" or len(obs) != 1 or obs[0] not in ENERGY_COUNTS
                or float(r["collision_energy_orig"]) != obs[0] or len(r["ms2_mzs"]) < 4):
            raise ValueError("An anonymous scan does not have the expected measured conditions")
        energies[obs[0]] += 1
        spectra[r["molecule_id"]].append(r)
    if (len(rows) != SCANS or len({r["spectrum_id"] for r in rows}) != SCANS
            or len(spectra) != CASES or spectra.keys() != proposals.keys() or dict(energies) != ENERGY_COUNTS):
        raise ValueError("Frozen C34 and measured E180 rosters differ")

    @lru_cache(maxsize=4096)
    def formula(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError("An archived C34 candidate has invalid SMILES")
        return hill(CalcMolFormula(molecule))

    predictions, selections = {}, {}
    for qid, group in sorted(spectra.items()):
        order = proposals[qid]["pc"]
        if len(order) != 25:
            raise ValueError("Unexpected C34 candidate budget")
        ordered_formulas = list(dict.fromkeys(f for s in order if (f := formula(s)) is not None))[:5]
        if not ordered_formulas:
            raise ValueError("No neutral Hill formula in the archived C34 candidates")
        predictions[qid] = dict(catalog=ordered_formulas[:1], c34_formulas=ordered_formulas)
        r = min(group, key=lambda r: (abs(r["collision_energy_ev"][0] - 40), r["spectrum_id"]))
        selections[qid] = dict(spectrum_id=r["spectrum_id"], recorded_single_ev=r["collision_energy_ev"][0],
                               instrument=r["instrument_type"], precursor_mz=r["precursor_mz"], adduct=r["adduct"])
    wanted = {r["catalog"][0] for r in predictions.values()}
    raw, geometry = lookup_raw(index_file, wanted)
    structures, normalized = official_structure_pool(raw, wanted)
    sizes = [len(structures[r["catalog"][0]]) for r in predictions.values()]
    pin = emit(out / (STEM + ".json"), dict(queries=predictions, selections=selections, formula_structures=structures))
    emit(out / (STEM + "_seal.json"), dict(status="sealed", cases=CASES, scans=SCANS,
         query_seal_sha256=MANIFEST, query_sha256=QUERY, c34_candidates_sha256=PINS["pc_lists.json"],
         index_seal_sha256=index_pin, index_file_sha256=index_file_pin,
         source_release_sha256=index["source_release_sha256"], prediction_sha256=pin,
         unique_first_formulas=len(wanted), available_cases=sum(n > 0 for n in sizes), all_candidates=sum(sizes),
         selected_energies=dict(Counter(r["recorded_single_ev"] for r in selections.values())),
         inspected_catalog=geometry | normalized, rdkit=rdBase.rdkitVersion, elapsed_seconds=monotonic()-start,
         protocol=PROTOCOL))


def grade(tmp, out, pool_pin, np234_pin, np234_data_pin):
    import csv
    from statistics import median

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function
    from legacy_e180_labels import blind_labels

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("The official identity runtime is required")
    pool_path = mounted(SLUG, STEM + "_seal.json")
    seal = checked(pool_path, pool_pin)
    frozen = checked(pool_path.with_name(STEM + ".json"), seal["prediction_sha256"])
    if (seal["status"] != "sealed" or seal["query_sha256"] != QUERY or seal["query_seal_sha256"] != MANIFEST
            or seal["c34_candidates_sha256"] != PINS["pc_lists.json"] or seal["cases"] != CASES
            or seal["protocol"] != PROTOCOL or frozen["queries"].keys() != frozen["selections"].keys()):
        raise ValueError("The completed pool must match the frozen E180 protocol")
    raw_name, roster_name = "e180_scan_pipeline_queries_ce.parquet", "e180_fresh_d3_panel.parquet"
    raw = mounted(RESERVE.split("/")[1], raw_name)
    roster = mounted(RESERVE.split("/")[1], roster_name)
    if digest(raw) != PINS[raw_name] or digest(roster) != PINS[roster_name]:
        raise ValueError("The historical E180 score-only lineage changed")
    mapped = blind_labels(blind_query(), raw).to_dict()
    lineage = {r["query"]: r for r in pq.read_table(roster).to_pylist()}
    if len(lineage) != CASES or set(mapped.values()) != lineage.keys() or mapped.keys() != frozen["queries"].keys():
        raise ValueError("Unmatched labels or anonymous pool case roster")
    keys = sorted(lineage)
    ordinals = [lineage[key]["selected_compact_row"] for key in keys]
    compact = mounted(COMPACT.split("/")[1], "e180_not_in_train.parquet")
    originals = pq.read_table(compact, columns=["smiles", "ik14"]).take(pa.array(ordinals)).to_pylist()
    identify = identity_function()
    by_key = {}
    for key, row in zip(keys, originals, strict=True):
        identity, _, _ = structures(identify, row["smiles"])
        if identity[0] != key or row["ik14"] != lineage[key]["raw_key"]:
            raise ValueError("The public compact record does not bind to the historical E180 identity")
        by_key[key] = row["smiles"]

    np_path = mounted(NP234, "np234_transfer_label_seal.json")
    np_seal = checked(np_path, np234_pin)
    if np_seal["status"] != "sealed" or np_seal["labels_sha256"] != np234_data_pin or np_seal["identities"] != 198:
        raise ValueError("The NP234 private score roster changed")
    np_labels = checked(np_path.with_name("np234_transfer_labels.json"), np234_data_pin)
    whuf_labels = checked(tmp / WHUF, WHUF_PIN)
    np_index = scope_index(identify, (s for row in np_labels.values() for s in row["equivalent_source_smiles"]))
    whuf_index = scope_index(identify, (r["smiles"] for r in whuf_labels.values()))
    if len(whuf_labels) != 42 or len(whuf_index[0]) != 41 or len(np_labels) != 198 or len(np_index[0]) != 198:
        raise ValueError("A prior comparison roster changed")

    rows, labels = [], {}
    for query, historical in sorted(mapped.items()):
        smiles = by_key[historical]
        identity, raw_key, scaffold = structures(identify, smiles)
        truth_formula = hill(CalcMolFormula(Chem.MolFromSmiles(smiles)))
        proposal = frozen["queries"][query]
        keys = {unpack_identity(r["identity"]) for r in frozen["formula_structures"][proposal["catalog"][0]]}
        row = dict(molecule_id=query, first_formula_correct=proposal["catalog"] == [truth_formula],
                   top5_formula_correct=truth_formula in proposal["c34_formulas"], candidates=len(keys),
                   truth_in_pool=identity in keys)
        for name, (identities, raw_keys, scaffolds) in (("np234", np_index), ("whuf", whuf_index)):
            row.update({name + "_official_identity_overlap": identity in identities,
                        name + "_raw_connectivity_overlap": raw_key in raw_keys,
                        name + "_nonempty_generic_scaffold_overlap": bool(scaffold and scaffold in scaffolds)})
        row["identity_disjoint"] = not any(value for k, value in row.items() if k.endswith("_overlap") and "scaffold" not in k)
        row["scaffold_disjoint"] = row["identity_disjoint"] and not any(value for k, value in row.items()
                                                                      if k.endswith("_scaffold_overlap"))
        rows.append(row)
        labels[query] = dict(smiles=smiles, official_identity=identity, raw_connectivity=raw_key, generic_scaffold=scaffold,
                             identity_disjoint=row["identity_disjoint"], scaffold_disjoint=row["scaffold_disjoint"])

    if (sum(r["first_formula_correct"] for r in rows), sum(r["top5_formula_correct"] for r in rows)) != (116, 120):
        raise ValueError("Label replay does not reproduce the independent archived C34 formula accuracies")

    def metrics(scope):
        return dict(cases=len(scope), first_formula_hits=sum(r["first_formula_correct"] for r in scope),
                    structure_hits=sum(r["truth_in_pool"] for r in scope),
                    median_candidates=median(r["candidates"] for r in scope) if scope else None,
                    all_candidates=sum(r["candidates"] for r in scope))

    table = out / (STEM + "_rows.csv")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    label_pin = emit(out / "e180121_score_only_labels.json", labels)
    grade_provenance = dict(status="sealed", cases=len(labels), query_sha256=QUERY, pool_seal_sha256=pool_pin,
                            label_sha256=label_pin, raw_sha256=PINS[raw_name], roster_sha256=PINS[roster_name],
                            compact_sha256=digest(compact), np234_label_seal_sha256=np234_pin, whuf_labels_sha256=WHUF_PIN)
    grade_seal_pin = emit(out / "e180121_score_only_labels_seal.json", grade_provenance)
    emit(out / (STEM + "_result.json"), dict(status="scored", pool_seal_sha256=pool_pin,
         score_only_label_seal_sha256=grade_seal_pin, per_query_sha256=digest(table),
         overlap={k: sum(r[k] for r in rows) for k in rows[0] if k.endswith("_overlap")},
         metrics={"all": metrics(rows), "identity_disjoint": metrics([r for r in rows if r["identity_disjoint"]]),
                  "identity_and_scaffold_disjoint": metrics([r for r in rows if r["scaffold_disjoint"]])},
         scope="Raw connectivity, official identity and nonempty generic Murcko overlap with the frozen NP234 and WHUF comparisons. No model training exposure is inferred from this overlap audit."))


def unpack_identity(raw):
    return raw[0], tuple(tuple(x) for x in raw[1])


def scope_index(identify, smiles):
    identities, raw, scaffold = map(set, zip(*(structures(identify, s) for s in smiles), strict=True))
    scaffold.discard(None)
    return identities, raw, scaffold


def build(args):
    import ast
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    refs = ROOT / "data/references"
    index = json.loads((refs / "075-coconut-formula-index-2026-11-28.json").read_bytes())
    if (index["status"] != "VERIFIED" or index["index_status"] != "COMPLETE"
            or index["result"]["index_seal_sha256"] != index["index_seal_sha256"]
            or index["result"]["index_sha256"] != index["index_seal"]["digest"]):
        raise ValueError("Require the verified formula-ordered COCONUT asset")
    dependencies = [BLIND]
    datasets = [common["WHEEL"]]
    slug = SLUG
    assets = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
    if args.stage == "extract":
        dependencies.extend([BASE, index["index"]])
        body = "\n".join(map(getsource, (lookup_raw, official_structure_pool, extract)))
        invoke = f"extract(out,{index['index_seal_sha256']!r},{index['index_seal']['digest']!r})"
    else:
        if not args.seal or len(args.seal) != 64 or any(c not in '0123456789abcdef' for c in args.seal):
            raise ValueError("Pin the actual completed E180 pool before independent grading")
        slug += "-score"
        np234 = json.loads((refs / "075-np234-transfer-freeze-2026-11-28.json").read_bytes())
        if np234["labels_status"] != "COMPLETE" or np234["labels_seal"]["identities"] != 198:
            raise ValueError("Require the actual completed NP234 label archive")
        labels = Path("/private/tmp/enveda-whuf-dimer") / WHUF
        if digest(labels) != WHUF_PIN:
            raise ValueError("The frozen WHUF score-only roster changed")
        assets[WHUF] = labels.read_bytes()
        legacy = HERE.parent / "pipeline_candidates/first_formula/score_blind_pair.py"
        fields, = (ast.literal_eval(node.value) for node in ast.parse(legacy.read_text()).body
                   if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SPECTRAL_FIELDS"
                                                             for t in node.targets))
        assets["legacy_e180_labels.py"] = ("from hashlib import sha256\nimport json\nimport numpy as np\nimport pandas as pd\n"
                                          + f"SPECTRAL_FIELDS={fields!r}\n"
                                          + functions(legacy, ["scan_digest", "blind_labels"])).encode()
        dependencies.extend([RESERVE, np234["labels"], f"{OWNER}/{SLUG}/{args.version}"])
        datasets.append(COMPACT)
        body = (functions(HERE.parent / "library_support/np234_transfer_freeze.py", ["structures"]) + "\n"
                + "\n".join(map(getsource, (unpack_identity, scope_index, grade))))
        invoke = f"grade(tmp,out,{args.seal!r},{np234['labels_seal_sha256']!r},{np234['labels_seal']['labels_sha256']!r})"
    constants = ("SLUG", "STEM", "BLIND", "BASE", "RESERVE", "COMPACT", "MANIFEST", "QUERY", "PINS", "PROTOCOL",
                 "WHUF", "WHUF_PIN", "NP234", "CASES", "SCANS", "ENERGY_COUNTS", "INDEX", "PARQUET", "SEAL", "COLUMNS")
    definitions = "\n".join(f"{name}={globals()[name]!r}" for name in constants)
    helpers = "\n".join(map(getsource, (checked, digest, emit, hill, mounted, blind_query)))
    packed = {name: common["pack"](blob) for name, blob in assets.items()}
    entry = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{definitions}
{helpers}
{body}
with tempfile.TemporaryDirectory(prefix='e180121-catalog-pool-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(invoke, '    ')}
"""
    compile(entry, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(entry)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", kernel_type="script", language="python",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=dependencies, dataset_sources=datasets, competition_sources=[])
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
