"""Seal independent SAVI-2020 structures in frozen anonymous E180 precursor windows."""

import bisect
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SOURCE = "https://cactus.nci.nih.gov/download/savi_download/savi_diversity/savi3mil2.sdf"
SOURCE_BYTES = 7_450_486_016
SOURCE_ETAG = '"1bc156500-5d5657953a290"'
SOURCE_PREFIX_SHA256 = "e1e6896c5c0f38271e0ee75259d2bc54421dd6022826b4e2fc07774c1c80f8c7"
EXPECTED_RECORDS = 2_955_416
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
SOURCE_DOI = "https://doi.org/10.35115/37N9-5738"
INPUTS = Path("/kaggle/input")
QUERY_KERNEL = "enveda-075-e180-nonprotonated-blind"
QUERY_SEAL = "6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950"
BLOCK_BYTES = 32 << 20
WORKERS = 3
BREAK = re.compile(rb"(?m)^\$\$\$\$\r?\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def install_rdkit():
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheel_hashes = {
        "cp312": "c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d",
        "cp313": "9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3",
    }
    wheel, = (p for p in INPUTS.rglob(f"rdkit-2026.3.3-{tag}-*.whl") if "rdkit-2026-3-3-wheel" in p.parts)
    if digest(wheel) != wheel_hashes[tag]:
        raise ValueError("RDKit distribution changed")
    site_path = "/tmp/savi_windows_rdkit"
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-index", "--no-deps", "--target", site_path, str(wheel)], check=True)
    sys.path.insert(0, site_path)
    from rdkit import rdBase
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Wrong RDKit version")


def make_windows():
    import pyarrow.parquet as pq

    seal_path, = (p for p in INPUTS.rglob("blind_manifest.json") if QUERY_KERNEL in p.parts)
    seal = json.loads(seal_path.read_bytes())
    if digest(seal_path) != QUERY_SEAL or (seal["status"], seal["molecules"], seal["spectra"]) != ("frozen", 57, 201):
        raise ValueError("Unexpected anonymous manifest")
    query_path = seal_path.parent / "test.parquet"
    if digest(query_path) != seal["files"]["test.parquet"]:
        raise ValueError("Anonymous query changed")

    # Same adduct shifts as the frozen E180 measured precursor transfer.
    proton = 1.007276466621
    water = 18.010564684
    shifts = {"[M-H]-": -proton, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
              "[M-H2O+H]+": proton-water, "[M+K]+": 38.963158,
              "[M-H2O-H]-": -proton-water, "[M+CH2O2-H]-": 46.005479304-proton,
              "[M+Cl]-": 34.968852682+.000548580, "[M-2H2O+H]+": proton-2*water}
    cols = ["molecule_id", "spectrum_id", "adduct", "ionization_mode", "precursor_mz"]
    rows = pq.read_table(query_path, columns=cols).to_pylist()
    grouped = defaultdict(list)
    for row in rows:
        mz = float(row["precursor_mz"])
        adduct = row["adduct"]
        polarity = "positive" if adduct.endswith("+") else "negative"
        if not (math.isfinite(mz) and mz > 0 and row["ionization_mode"] == polarity
                and re.fullmatch(r"m_[a-f0-9]{28}", row["molecule_id"])
                and re.fullmatch(r"s_[a-f0-9]{28}", row["spectrum_id"])):
            raise ValueError("Unexpected anonymous precursor record")
        grouped[row["molecule_id"]].append((mz, shifts[adduct]))
    if len(grouped) != 57 or len(rows) != 201 or len({r["spectrum_id"] for r in rows}) != 201:
        raise ValueError("Unexpected anonymous query roster")
    windows = {}
    for query, scans in sorted(grouped.items()):
        center = median(mz-offset for mz, offset in scans)
        native = [center/(1+4.6e-6), center/(1-3e-6)]
        per_scan = sorted({(mz*(1-3e-6)-offset, mz*(1+3e-6)-offset) for mz, offset in scans})
        windows[query] = dict(center_da=center, median_native_window_da=native, scan_windows_da=per_scan)
    return seal["files"]["test.parquet"], windows


def fetch_range(start, stop):
    headers = {"Range": f"bytes={start}-{stop-1}", "If-Match": SOURCE_ETAG,
               "Accept-Encoding": "identity", "User-Agent": "CASMI offline SAVI-2020 index"}
    for attempt in range(4):
        try:
            with urlopen(Request(SOURCE, headers=headers), timeout=45) as response:
                expected_range = f"bytes {start}-{stop-1}/{SOURCE_BYTES}"
                if (response.status, response.headers.get("Content-Range"), response.headers.get("ETag")) != (
                    206, expected_range, SOURCE_ETAG
                ):
                    raise ValueError("Fixed source did not return expected ETag and byte range")
                wanted = stop - start
                if response.headers.get("Content-Length") != str(wanted):
                    raise ValueError("Fixed source returned unexpected content length")
                block = response.read(wanted + 1)
                if len(block) != wanted:
                    raise OSError("Incomplete source range")
                return block
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 3:
                raise
        except (URLError, OSError) as error:
            if attempt == 3:
                raise RuntimeError(f"Source range failed at byte {start}") from error
        time.sleep(2**attempt)
    raise RuntimeError("Unreachable range retry result")


def source_blocks(stats, source_hash):
    tail = b""
    for start in range(0, SOURCE_BYTES, BLOCK_BYTES):
        block = fetch_range(start, min(start+BLOCK_BYTES, SOURCE_BYTES))
        if start == 0 and sha256(block[:512 << 10]).hexdigest() != SOURCE_PREFIX_SHA256:
            raise ValueError("Named source differs from the bounded probe")
        source_hash.update(block)
        stats["source_bytes_read"] += len(block)
        combined = tail + block
        end = max(combined.rfind(b"\n$$$$\n") + len(b"\n$$$$\n"),
                  combined.rfind(b"\n$$$$\r\n") + len(b"\n$$$$\r\n"))
        if end < len(b"\n$$$$\r\n"):
            raise ValueError("No record boundary in a source block")
        tail = combined[end:]
        if len(tail) > 131072:
            raise ValueError("Unusually long SDF record")
        yield combined[:end]
    if tail.strip():
        raise ValueError("Partial final SDF record")


def parse_block(blob, intervals):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    counts = Counter(sdf_records=sum(1 for _ in BREAK.finditer(blob)))
    supplier = Chem.ForwardSDMolSupplier(BytesIO(blob))
    uncharger = rdMolStandardize.Uncharger()
    low = [item[0] for item in intervals]
    widest = max(high-start for start, high, _, _ in intervals)
    matches = {}
    field_names = set()
    for index, mol in enumerate(supplier):
        if mol is None:
            counts["invalid"] += 1
            continue
        counts["parsed"] += 1
        if index < 10:
            field_names.update(mol.GetPropNames())
        if len(Chem.GetMolFrags(mol)) != 1:
            counts["multi_component"] += 1
            continue
        if Chem.GetFormalCharge(mol):
            mol = uncharger.uncharge(mol)
            if Chem.GetFormalCharge(mol):
                counts["non_neutralizable"] += 1
                continue
        mass = CalcExactMolWt(mol)
        counts["neutral_mass_computed"] += 1
        hits = defaultdict(set)
        for j in range(bisect.bisect_left(low, mass-widest-1e-9), bisect.bisect_right(low, mass)):
            _, hi, query, kind = intervals[j]
            if mass <= hi:
                hits[query].add(kind)
        if not hits:
            continue
        formula = CalcMolFormula(mol)
        Chem.RemoveStereochemistry(mol)
        smiles = Chem.MolToSmiles(mol)
        source_id = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        for query, paths in hits.items():
            key = query, smiles
            if key not in matches:
                matches[key] = mass, formula, source_id, paths
            else:
                matches[key][-1].update(paths)
    if counts["parsed"] + counts["invalid"] != counts["sdf_records"]:
        raise ValueError("SDF parser and physical record count disagree")
    return counts, matches, field_names


def scan(windows):
    intervals = sorted([(*details["median_native_window_da"], query, "median_native")
                        for query, details in windows.items()] +
                       [(*bounds, query, "scan_union_3ppm")
                        for query, details in windows.items() for bounds in details["scan_windows_da"]])
    source_stats = Counter()
    source_hash = sha256()
    joined = {}
    fields = set()
    pending = deque()
    started = time.monotonic()

    def collect(future):
        counts, matches, names = future.result()
        source_stats.update(counts)
        fields.update(names)
        for key, hit in matches.items():
            if key not in joined:
                joined[key] = hit
            else:
                joined[key][-1].update(hit[-1])

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for part_index, block in enumerate(source_blocks(source_stats, source_hash), 1):
            pending.append(pool.submit(parse_block, block, intervals))
            if len(pending) >= WORKERS+1:
                collect(pending.popleft())
            if part_index % 8 == 0:
                print(f"read_bytes={source_stats['source_bytes_read']} parsed={source_stats['parsed']} "
                      f"elapsed_s={time.monotonic()-started:.1f}", flush=True)
        while pending:
            collect(pending.popleft())
    if source_stats["source_bytes_read"] != SOURCE_BYTES or source_stats["sdf_records"] != EXPECTED_RECORDS:
        raise ValueError(f"Unexpected full source count or byte size: {dict(source_stats)}")
    return joined, dict(source_stats), source_hash.hexdigest(), sorted(fields), round(time.monotonic()-started, 2)


def seal(out):
    query_sha, windows = make_windows()
    install_rdkit()
    hits, counts, source_hash, props, duration = scan(windows)
    candidate_file = out / "e18057_savi_candidates.csv.gz"
    aggregate = {query: {"median_native": 0, "scan_union_3ppm": 0, "union": 0} for query in windows}
    columns = ["molecule_id", "smiles", "neutral_exact_mass_da", "formula", "source_id",
               "median_native", "scan_union_3ppm"]
    order = sorted(hits.items(), key=lambda item: (
        item[0][0], abs(item[1][0]-windows[item[0][0]]["center_da"]), item[0][1]))
    with candidate_file.open("wb") as binary, gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as zipped:
        with TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(columns)
            for (query, smiles), (mass, formula, source_id, kinds) in order:
                writer.writerow([query, smiles, format(mass, ".10f"), formula, source_id,
                                 int("median_native" in kinds), int("scan_union_3ppm" in kinds)])
                aggregate[query]["union"] += 1
                for kind in kinds:
                    aggregate[query][kind] += 1
    out_fields = dict(
        status="sealed", source=SOURCE, source_release="NCI SAVI-2020 3M diversity",
        source_doi=SOURCE_DOI, source_license=LICENSE, source_etag=SOURCE_ETAG, source_sha256=source_hash,
        source_sampled_property_names=props, source_stats=counts, seconds=duration, rdkit="2026.03.3",
        query_manifest_sha256=QUERY_SEAL, anonymous_query_parquet_sha256=query_sha,
        code_sha256=digest(Path(__file__)), candidates_sha256=digest(candidate_file),
        total_query_candidate_pairs=len(hits), total_distinct_candidates=len({smiles for _, smiles in hits}),
        windows=windows, counts_by_query=aggregate,
        scope="Measured anonymous precursors and independent SAVI-2020 structures only. No score or identity labels.",
    )
    receipt = out / "e18057_savi_seal.json"
    receipt.write_text(json.dumps(out_fields, allow_nan=False, indent=2)+"\n")
    print(json.dumps(dict(source_stats=counts, source_sha256=source_hash, sampled_property_names=props,
                          candidate_pairs=len(hits), candidates_sha256=out_fields["candidates_sha256"],
                          seal_sha256=digest(receipt), seconds=duration)), flush=True)


if __name__ == "__main__":
    seal(Path("/kaggle/working"))
