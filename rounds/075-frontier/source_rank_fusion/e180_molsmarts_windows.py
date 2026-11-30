"""Read only the original MOLSMARTS member and freeze blinded E180 windows."""

import argparse
import bisect
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import file_digest, sha256
from inspect import getsource
from io import TextIOWrapper
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median
import struct
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib

from e180_savi_windows import INPUTS, QUERY_KERNEL, QUERY_SEAL, digest, install_rdkit, make_windows


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-molsmarts-windows"
SOURCE = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/bd05d468-1a38-41c8-ba03-8024003d851f"
SOURCE_DOI = "10.17632/drwnzfbzns.1"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ARCHIVE_BYTES = 2_011_431_260
ARCHIVE_SHA256 = "679054fa087e2a88587b0bd16505db049dcaac57cee795cf1d4e70e620f2cb5d"
ARCHIVE_ETAG = '"557a5ee19eb8b25a5c584c6a0041f003-96"'
CENTRAL_START = 2_011_423_365
CENTRAL_SHA256 = "7064860b4d50a12bcba58433bda35541ae3fa3a1f6c19b9fcf624035984aef3e"
MEMBER = b"Project_dataset/molsmarts_props.csv"
MEMBER_HEADER_SHA256 = "0a8ff3d75fd96dd54147a8bcb86ac94715ad7a7c01728d3f36655c8d8eb9c298"
MEMBER_PREFIX_SHA256 = "e04f3c9caa549232761c70a227dec80fbe442025f773343ecbed248a2f0b5a29"
MEMBER_PACKED_BYTES = 1_431_308_149


def fetch_bytes(start, stop):
    hdr = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity", "User-Agent": "CASMI MOLSMARTS single-file index"}
    expected_range = f"bytes {start}-{stop-1}/{ARCHIVE_BYTES}"
    for attempt in range(5):
        try:
            with urlopen(Request(SOURCE, headers=hdr), timeout=90) as response:
                observed = (response.status, response.headers.get("Content-Range"), response.headers.get("ETag"))
                if observed != (206, expected_range, ARCHIVE_ETAG):
                    raise ValueError(f"Unexpected frozen archive range {observed!r} for {expected_range}")
                content = response.read(stop-start+1)
                if len(content) != stop-start:
                    raise IOError("Incomplete archive byte range")
                return content
        except (HTTPError, URLError, OSError):
            if attempt == 4:
                raise
            time.sleep(3*(2**attempt))


def member_bounds():
    data = fetch_bytes(CENTRAL_START, ARCHIVE_BYTES)
    end = struct.unpack_from("<4sHHHHIIH", data, len(data)-22)
    if sha256(data).hexdigest() != CENTRAL_SHA256 or end != (b"PK\x05\x06", 0, 0, 65, 65, 7873, CENTRAL_START, 0):
        raise ValueError("Frozen archive central directory differs")
    cursor, choices = 0, []
    for _ in range(end[4]):
        h = struct.unpack_from("<4s6H3I5H2I", data, cursor)
        if h[0] != b"PK\x01\x02":
            raise ValueError("Invalid archive member directory")
        name_start = cursor+46
        name_stop = name_start+h[10]
        extras_stop = name_stop+h[11]
        name = data[name_start:name_stop]
        if name == MEMBER:
            crc, packed, unpacked = h[7:10]
            if packed != MEMBER_PACKED_BYTES or h[4] != 8 or h[3] & 1:
                raise ValueError("Unexpected compressed MOLSMARTS member")
            extras = data[name_stop:extras_stop]
            if unpacked == 0xffffffff:
                at = 0
                while at < len(extras):
                    tag, size = struct.unpack_from("<HH", extras, at)
                    if tag == 1 and size >= 8:
                        unpacked = struct.unpack_from("<Q", extras, at+4)[0]
                        break
                    at += 4+size
                if unpacked == 0xffffffff:
                    raise ValueError("Missing author member ZIP64 size")
            offset = h[-1]
            raw_header = fetch_bytes(offset, offset+30)
            header = struct.unpack("<4s5H3I2H", raw_header)
            if header[0] != b"PK\x03\x04" or header[3] != 8 or header[-2] != len(MEMBER):
                raise ValueError("Author member local ZIP header differs")
            data_start = offset+30+header[-2]+header[-1]
            local_name = fetch_bytes(offset+30, data_start)
            if local_name[:header[-2]] != MEMBER or sha256(raw_header+local_name).hexdigest() != MEMBER_HEADER_SHA256:
                raise ValueError("Range does not name the author-generated member")
            choices.append((data_start, packed, unpacked, crc))
        cursor = extras_stop+h[12]
    if cursor != end[5]:
        raise ValueError("ZIP directory byte count differs")
    choice, = choices
    return choice


def source_blocks(audit):
    start, packed, unpacked, crc = member_bounds()
    raw_hash, data_hash = sha256(), sha256()
    audit.update(compressed_start=start, compressed_bytes=packed, uncompressed_bytes=unpacked, crc32=f"{crc:08x}",
                 publisher_object=SOURCE, central_sha256=CENTRAL_SHA256, local_header_sha256=MEMBER_HEADER_SHA256)
    print(f"Verified {MEMBER.decode()} at byte {start}, compressed={packed}, uncompressed={unpacked}", flush=True)
    decoder = zlib.decompressobj(-15)
    tail = b""
    total, actual_crc = 0, 0
    for lo in range(start, start+packed, 8 << 20):
        block = fetch_bytes(lo, min(start+packed, lo+(8 << 20)))
        if lo == start and sha256(block[:4096]).hexdigest() != MEMBER_PREFIX_SHA256:
            raise ValueError("Publisher author-member prefix differs from the fixed source")
        raw_hash.update(block)
        inflated = decoder.decompress(block)
        data_hash.update(inflated)
        total += len(inflated)
        actual_crc = zlib.crc32(inflated, actual_crc)
        payload = tail+inflated
        j = payload.rfind(b"\n")+1
        if j:
            yield payload[:j]
        tail = payload[j:]
        if len(tail) > 1 << 20:
            raise ValueError("Unsupported multi-megabyte CSV record")
    if not decoder.eof or decoder.unused_data or decoder.flush():
        raise ValueError("MOLSMARTS compressed member did not end at its pinned boundary")
    if total != unpacked or actual_crc != crc:
        raise ValueError("Uncompressed byte count or ZIP CRC differs")
    if tail:
        yield tail
    audit.update(compressed_sha256=raw_hash.hexdigest(), uncompressed_sha256=data_hash.hexdigest())


def parse(block, line_baseline, smiles_index, columns, intervals):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    uncharge = rdMolStandardize.Uncharger()
    low = [item[0] for item in intervals]
    span = max(hi-lo for lo, hi, _, _ in intervals)
    rows = csv.reader(block.decode("utf-8").splitlines(), strict=True)
    stats, matches = Counter(), {}
    for index, row in enumerate(rows, line_baseline):
        if len(row) != columns:
            raise ValueError("Missing field or multiline molecule record")
        stats["rows"] += 1
        text = row[smiles_index]
        if "." in text:
            stats["multi_component"] += 1
            continue
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            stats["invalid_smiles"] += 1
            continue
        if Chem.GetFormalCharge(mol):
            mol = uncharge.uncharge(mol)
            if Chem.GetFormalCharge(mol):
                stats["non_neutralizable"] += 1
                continue
        mass = CalcExactMolWt(mol)
        stats["mass_computed"] += 1
        flags = defaultdict(set)
        start = bisect.bisect_left(low, mass-span-1e-9)
        for j in range(start, bisect.bisect_right(low, mass)):
            _, upper, q, kind = intervals[j]
            if mass <= upper:
                flags[q].add(kind)
        if not flags:
            continue
        formula = CalcMolFormula(mol)
        Chem.RemoveStereochemistry(mol)
        smiles = Chem.MolToSmiles(mol)
        for q, kinds in flags.items():
            key = q, smiles
            if key not in matches:
                matches[key] = mass, formula, index, kinds
            else:
                matches[key][-1].update(kinds)
    return stats, matches


def scan(out):
    query_sha, windows = make_windows()
    install_rdkit()
    intervals = sorted([(*item["median_native_window_da"], q, "median_native") for q, item in windows.items()] +
                       [(*w, q, "scan_union_3ppm") for q, item in windows.items() for w in item["scan_windows_da"]])
    source, stats, start_time = {}, Counter(), time.monotonic()
    blocks = source_blocks(source)
    first = next(blocks)
    header_raw, _, rest = first.partition(b"\n")
    names = next(csv.reader([header_raw.decode("utf-8-sig")], strict=True))
    smiles_index, = [i for i, key in enumerate(names) if key.strip().lower() in ("smiles", "canonical_smiles")]
    print("MOLSMARTS columns", names, flush=True)
    pending, hits = deque(), {}

    def collect(f):
        counts, matches = f.result()
        stats.update(counts)
        for q, value in matches.items():
            if q not in hits:
                hits[q] = value
            else:
                hits[q][-1].update(value[-1])

    from itertools import chain
    position, next_progress = 1, 1_000_000
    with ProcessPoolExecutor(max_workers=3) as pool:
        for block in chain((rest,), blocks):
            if not block:
                continue
            pending.append(pool.submit(parse, block, position, smiles_index, len(names), intervals))
            position += block.count(b"\n") + (not block.endswith(b"\n"))
            if len(pending) >= 4:
                collect(pending.popleft())
            if stats["rows"] >= next_progress:
                print(f"rows={stats['rows']} queued={position-1} wall_s={time.monotonic()-start_time:.1f}", flush=True)
                next_progress = (stats["rows"]//1_000_000+1)*1_000_000
        while pending:
            collect(pending.popleft())
    if stats["rows"] != position-1 or stats["rows"] != sum(stats[k] for k in ("mass_computed", "invalid_smiles", "multi_component", "non_neutralizable")):
        raise ValueError("CSV loss between published member and atom-mass scan")
    outpath = out / "e18057_molsmarts_candidates.csv.gz"
    aggregate = {q: {"median_native": 0, "scan_union_3ppm": 0, "union": 0} for q in windows}
    with outpath.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as encoded:
        with TextIOWrapper(encoded, encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("molecule_id", "smiles", "neutral_exact_mass_da", "formula", "source_id", "median_native", "scan_union_3ppm"))
            for (q, smiles), (mass, formula, row, kinds) in sorted(hits.items()):
                writer.writerow((q, smiles, format(mass, ".10f"), formula, row, int("median_native" in kinds), int("scan_union_3ppm" in kinds)))
                aggregate[q]["union"] += 1
                for kind in kinds:
                    aggregate[q][kind] += 1
    seal = dict(status="sealed", source_doi=SOURCE_DOI, source_license=LICENSE, author_member=MEMBER.decode(),
                archive_bytes=ARCHIVE_BYTES, archive_registry_sha256=ARCHIVE_SHA256, archive_etag=ARCHIVE_ETAG,
                member=source, source_sha256=source["uncompressed_sha256"], parsed_header=names,
                source_stats=dict(stats), total_query_candidate_pairs=len(hits),
                query_manifest_sha256=QUERY_SEAL, anonymous_query_parquet_sha256=query_sha, windows=windows,
                counts_by_query=aggregate, candidates_sha256=digest(outpath), code_sha256=digest(Path(__file__)),
                seconds=round(time.monotonic()-start_time, 2), scope="Only the complete published author-generated MOLSMARTS member and anonymous mass windows. No structures or score labels in the prediction inputs.")
    path = out / "e18057_molsmarts_seal.json"
    path.write_text(json.dumps(seal,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in seal.items() if k not in ("windows", "counts_by_query")}), flush=True)


def build(out):
    cfg = run_path(str(HERE.parent/"virtual_np/build.py"))
    constants = ("SOURCE", "SOURCE_DOI", "LICENSE", "ARCHIVE_BYTES", "ARCHIVE_SHA256", "ARCHIVE_ETAG", "CENTRAL_START",
                 "CENTRAL_SHA256", "MEMBER", "MEMBER_HEADER_SHA256", "MEMBER_PREFIX_SHA256", "MEMBER_PACKED_BYTES",
                 "QUERY_KERNEL", "QUERY_SEAL")
    code = ("import bisect,csv,gzip,json,math,re,struct,subprocess,sys,time,zlib\n"
            "from collections import Counter,defaultdict,deque\nfrom concurrent.futures import ProcessPoolExecutor\n"
            "from hashlib import file_digest,sha256\nfrom io import TextIOWrapper\nfrom pathlib import Path\n"
            "from statistics import median\nfrom urllib.error import HTTPError,URLError\nfrom urllib.request import Request,urlopen\n"
            "INPUTS=Path('/kaggle/input')\n" + "\n".join(f"{name}={globals()[name]!r}" for name in constants) + "\n"
            + "\n".join(map(getsource, (digest, install_rdkit, make_windows, fetch_bytes, member_bounds, source_blocks, parse, scan)))
            + "\nif __name__=='__main__':scan(Path('/kaggle/working'))\n")
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(code)
    metadata = dict(id="jiyujia/"+SLUG,title=SLUG,language="python",kernel_type="script",code_file="run.py",
                    is_private=True,enable_internet=True,enable_gpu=False,docker_image=cfg["IMAGE"],
                    dataset_sources=[cfg["WHEEL"]+"/1"],competition_sources=[],kernel_sources=["jiyujia/"+QUERY_KERNEL+"/2"])
    (out/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    build(parser.parse_args().out)
