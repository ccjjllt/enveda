"""Build a formula-ordered COCONUT Parquet and verify exact NP60 retrieval."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_prior import OWNER, ROOT, SOURCE, SOURCE_RECEIPT, checked, digest, emit, hill, mounted


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-coconut-formula-index"
NP60 = "enveda-075-np60-catalog-novelty"
PARQUET = "coconut_formula_index.parquet"
SEAL = "coconut_formula_index_seal.json"
COLUMNS = ("formula", "source_row", "canonical_smiles", "identifier", "standard_inchi_key")
GROUP_SIZE = 8192


def make_index(out):
    from collections import Counter
    import csv
    from io import TextIOWrapper
    from time import monotonic
    from zipfile import ZipFile
    import pyarrow as pa
    import pyarrow.parquet as pq

    started = monotonic()
    version = mounted(SOURCE, "coconut_2026_full_source_receipt.json")
    source = checked(version, SOURCE_RECEIPT)
    archive = version.with_name(source["filename"])
    if source["license"] != "CC0-1.0" or source["version"] != "2026-11" or digest(archive) != source["sha256"]:
        raise ValueError("A different COCONUT release was mounted")
    rows, count = [], Counter()
    csv.field_size_limit(64 * 1024 * 1024)
    with ZipFile(archive) as zipped:
        info = zipped.getinfo(source["csv_member"])
        if info.file_size != source["csv_bytes"] or f"{info.CRC:08x}" != source["csv_crc32"]:
            raise ValueError("Changed COCONUT CSV member")
        with zipped.open(info) as stream, TextIOWrapper(stream, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames != source["columns"]:
                raise ValueError("Changed COCONUT columns")
            for pos, row in enumerate(reader, 1):
                count["source_rows"] += 1
                formula = hill((row.get("molecular_formula") or "").strip())
                if formula is None:
                    count["unusable_formula"] += 1
                    continue
                smiles = (row.get("canonical_smiles") or "").strip()
                if not smiles or "." in smiles or row.get("formal_charge", "").strip() not in {"0", "0.0"}:
                    count["source_charge_or_components"] += 1
                    continue
                rows.append((formula, pos, smiles, row["identifier"], row.get("standard_inchi_key", "")))
    if count["source_rows"] != 738793 or not rows:
        raise ValueError("Incomplete COCONUT CSV")
    scan_seconds = monotonic() - started

    rows.sort()
    count["index_rows"] = len(rows)
    count["index_formulas"] = len({r[0] for r in rows})
    types = (pa.string(), pa.int32(), pa.string(), pa.string(), pa.string())
    data = pa.Table.from_arrays([pa.array([r[i] for r in rows], type=dtype) for i, dtype in enumerate(types)],
                                names=list(COLUMNS))
    index = out / PARQUET
    pq.write_table(data, index, compression="zstd", compression_level=7, row_group_size=GROUP_SIZE, write_statistics=True)
    groups = pq.ParquetFile(index).metadata.num_row_groups
    index_sha = digest(index)
    emit(out / SEAL, dict(status="sealed", source_release=source["version"], license=source["license"],
         source_release_sha256=source["sha256"], source_receipt_sha256=SOURCE_RECEIPT, source_csv_bytes=info.file_size,
         source_archive_bytes=archive.stat().st_size, digest=index_sha, bytes=index.stat().st_size, counts=dict(count),
         row_groups=groups, row_group_size=GROUP_SIZE, columns=COLUMNS, scan_seconds=round(scan_seconds, 3),
         wall_seconds=round(monotonic()-started, 3), pyarrow=pa.__version__,
         policy="Index all source rows matching the Hill and neutral single-component lexical filter. Retain unmodified source IDs and keys plus original source order. Normalize chemistry only for queried formulas."))


def lookup_raw(index, wanted):
    """Read only row groups whose ordered Hill formula range intersects the request."""
    from bisect import bisect_left
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    wanted = sorted(set(wanted))
    reader = pq.ParquetFile(index)
    metadata = reader.metadata
    column = reader.schema_arrow.get_field_index("formula")
    keep = []
    for g in range(metadata.num_row_groups):
        stats = metadata.row_group(g).column(column).statistics
        pos = bisect_left(wanted, stats.min)
        if pos < len(wanted) and wanted[pos] <= stats.max:
            keep.append(g)
    subset = reader.read_row_groups(keep, columns=list(COLUMNS))
    wanted_array = pa.array(wanted, type=pa.string())
    raw = subset.filter(pc.is_in(subset["formula"], value_set=wanted_array)).to_pylist()
    return raw, dict(total_groups=metadata.num_row_groups, read_groups=len(keep),
                     rows_in_read_groups=subset.num_rows, exact_formula_rows=len(raw))


def official_structure_pool(rows, wanted):
    """Apply the same official identity and variant grouping as the frozen ZIP scan."""
    from collections import Counter
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    structures = {f: {} for f in wanted}
    counts = Counter()
    for row in rows:
        formula, smiles = row["formula"], row["canonical_smiles"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
            counts["excluded_structure_charge_components_or_parse"] += 1
            continue
        if hill(CalcMolFormula(mol)) != formula:
            counts["excluded_rdkit_formula_disagreement"] += 1
            continue
        key = identify(smiles)
        if key is None:
            counts["excluded_metric_normalization_failure"] += 1
            continue
        counts["valid_source_rows"] += 1
        variants = structures[formula].setdefault(key, {})
        variant = variants.setdefault(smiles, dict(smiles=smiles, exact_mass=CalcExactMolWt(mol), sources=[]))
        variant["sources"].append(dict(identifier=row["identifier"], standard_inchi_key=row["standard_inchi_key"]))
    pool = {f: [dict(identity=key, variants=sorted(v.values(), key=lambda r: r["smiles"]))
                 for key, v in sorted(entries.items())] for f, entries in sorted(structures.items())}
    return pool, dict(counts)


def compare_np60(out, index_pin, np60_pin):
    from time import monotonic
    from rdkit import rdBase

    started = monotonic()
    index_seal = mounted(SLUG, SEAL)
    index = index_seal.with_name(PARQUET)
    indexed = checked(index_seal, index_pin)
    pool_seal = mounted(NP60, "np60_catalog_novelty_seal.json")
    baseline = checked(pool_seal, np60_pin)
    archived = checked(pool_seal.with_name("np60_catalog_novelty_pool.json"), baseline["pool_sha256"])
    if (indexed["source_release_sha256"] != baseline["source_release_sha256"] or indexed["status"] != "sealed"
            or digest(index) != indexed["digest"] or baseline["cases"] != 60 or baseline["protonated_cases"] != 47):
        raise ValueError("The Parquet and frozen NP60 pool differ in source custody")
    wanted = {f for r in archived["queries"].values() if r is not None for f in r["catalog"]}
    selection_started = monotonic()
    raw, geometry = lookup_raw(index, wanted)
    lookup_seconds = monotonic()-selection_started
    observed, stats = official_structure_pool(raw, wanted)
    expected = archived["formula_structures"]
    geometry_bytes = lambda data: json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    expected_sha = sha256(geometry_bytes(expected)).hexdigest()
    observed_sha = sha256(geometry_bytes(observed)).hexdigest()
    exclusions = baseline["inspected_catalog"]
    if (expected_sha != observed_sha or stats["valid_source_rows"] != exclusions["valid_source_rows"]
            or geometry["exact_formula_rows"] != exclusions["formula_matching_rows"]-exclusions["excluded_catalog_charge_or_components"]):
        raise ValueError("Indexed structures, literal variants, exact masses or source ordering differ from the frozen ZIP extraction")
    n_identities = sum(len(values) for values in observed.values())
    n_literals = sum(len(item["variants"]) for values in observed.values() for item in values)
    emit(out / "coconut_formula_index_np60.json", dict(status="verified", index_seal_sha256=index_pin,
         np60_pool_seal_sha256=np60_pin, index_sha256=indexed["digest"], rdkit=rdBase.rdkitVersion,
         np60_pool_sha256=baseline["pool_sha256"], expected_normalized_geometry_sha256=expected_sha,
         reproduced_normalized_geometry_sha256=observed_sha, cohort_queries=baseline["cases"],
         eligible_queries=baseline["protonated_cases"], formulas=len(wanted), formula_identities=n_identities,
         literal_formula_variants=n_literals, rows=dict(**geometry, **stats),
         raw_index_lookup_seconds=round(lookup_seconds, 3), pipeline_seconds=round(monotonic()-selection_started, 3),
         wall_seconds=round(monotonic()-started, 3), scope="Exact NP60 formula-candidate geometry and source order. No ranking or labels."))


def build(args):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    index_build = args.stage == "index"
    slug = SLUG if index_build else SLUG+"-verify"
    refs = [f"{OWNER}/{SOURCE}/1"]
    if index_build:
        methods = (make_index,)
        invoke = "make_index(out)\n"
        packed = {}
    else:
        archive = json.loads((ROOT/"data/references/075-np60-catalog-novelty-2026-11-28.json").read_bytes())
        if archive["status"] != "SCORED" or not args.seal or len(args.seal) != 64:
            raise ValueError("Expected completed NP60 pool and formula-index seals")
        refs = [f"{OWNER}/{SLUG}/{args.version}", archive["prediction"]]
        methods = (lookup_raw, official_structure_pool, compare_np60)
        packed = {"c39_request_cache.py":common["pack"]((HERE.parent/"virtual_np/c39_request_cache.py").read_bytes())}
        invoke = f"compare_np60(out,{args.seal!r},{archive['seal_sha256']!r})\n"
    constants = {name:globals()[name] for name in ("SOURCE", "SOURCE_RECEIPT", "SLUG", "NP60", "PARQUET", "SEAL", "COLUMNS", "GROUP_SIZE")}
    defs = "\n".join(f"{key}={value!r}" for key,value in constants.items())
    source = "\n".join(map(getsource, (checked, digest, emit, mounted, hill, *methods)))
    code = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{'' if index_build else common['METRIC_BOOTSTRAP']}
{defs}
{source}
with tempfile.TemporaryDirectory(prefix='coconut-formula-index-') as directory:
    tmp=Path(directory)
    for filename,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(filename)
        (tmp/filename).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(invoke, '    ')}"""
    compile(code, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"run.py").write_text(code)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=refs, dataset_sources=[] if index_build else [common["WHEEL"]], competition_sources=[])
    (args.out/"kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("index","verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
