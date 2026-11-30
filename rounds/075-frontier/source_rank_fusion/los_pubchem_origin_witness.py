"""Audit E18057 coverage using only the two official PubChem Compound downloads."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
from hashlib import sha256
from inspect import getsource
import io
import json
from pathlib import Path
import re
from runpy import run_path
import time

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-los-pubchem-origin-witness"
BASE = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
INCHI_ARCHIVE = "CID-InChI-Key.gz"
SMILES_ARCHIVE = "CID-SMILES.gz"
ARCHIVES = (INCHI_ARCHIVE, SMILES_ARCHIVE)
RESULT = "los_pubchem_origin_witness.json"


def snapshot(session, archive):
    with session.head(BASE + archive, headers={"Accept-Encoding": "identity"},
                      allow_redirects=False, timeout=(30, 60)) as response:
        response.raise_for_status()
        size = response.headers.get("Content-Length", "")
        modified = response.headers.get("Last-Modified")
        if response.status_code != 200 or not size.isdigit() or int(size) <= 0 or not modified:
            raise ValueError(f"Missing snapshot metadata for {archive}")
        return dict(url=BASE + archive, compressed_bytes=int(size), last_modified=modified,
                    etag=response.headers.get("ETag"), accept_ranges=response.headers.get("Accept-Ranges"))


def archive_chunks(session, archive, meta, result):
    import requests

    size = meta["compressed_bytes"]
    offset = 0
    checksum = sha256()
    requests_made = 0
    for attempt in range(8):
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-{size - 1}",
                   "If-Range": meta["etag"] or meta["last_modified"]}
        try:
            requests_made += 1
            with session.get(BASE + archive, headers=headers, stream=True, allow_redirects=False,
                             timeout=(30, 120)) as response:
                response.raise_for_status()
                partial = (response.status_code == 206 and response.headers.get("Content-Range")
                           == f"bytes {offset}-{size - 1}/{size}")
                full = (response.status_code == 200 and offset == 0
                        and response.headers.get("Content-Length") == str(size))
                if (not (partial or full) or response.headers.get("Last-Modified") != meta["last_modified"]
                        or (meta["etag"] is not None and response.headers.get("ETag") != meta["etag"])
                        or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
                    raise ValueError(f"Publisher snapshot or byte range changed during {archive}")
                for block in response.iter_content(1 << 20):
                    if offset + len(block) > size:
                        raise ValueError(f"Extra compressed bytes in {archive}")
                    offset += len(block)
                    checksum.update(block)
                    yield block
            if offset == size:
                break
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code not in (408, 429, 500, 502, 503, 504):
                raise
        except requests.RequestException:
            if offset == size:
                break
        if attempt < 7:
            time.sleep(min(5 + attempt * 5, 30))
    if offset != size:
        raise RuntimeError(f"Incomplete compressed stream for {archive}: {offset}/{size} bytes")
    result.update(compressed_sha256=checksum.hexdigest(), get_requests=requests_made)


class ChunkReader(io.RawIOBase):
    def __init__(self, chunks):
        super().__init__()
        self.chunks = chunks
        self.remaining = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, target):
        if not self.remaining:
            self.remaining = memoryview(next(self.chunks, b""))
        length = min(len(target), len(self.remaining))
        target[:length] = self.remaining[:length]
        self.remaining = self.remaining[length:]
        return length


def scan_ordered(session, archive, meta, process):
    result = dict(meta)
    started = time.monotonic()
    rows = malformed = decoded_bytes = first_cid = last_cid = 0
    cid_hash = sha256()
    chunks = archive_chunks(session, archive, meta, result)
    with closing(chunks), io.BufferedReader(ChunkReader(chunks), 1 << 20) as source:
        with gzip.GzipFile(fileobj=source) as compressed, io.BufferedReader(compressed, 1 << 20) as table:
            while line := table.readline(1 << 20):
                cid_text, separator, payload = line.partition(b"\t")
                if not separator or not line.endswith(b"\n") or not cid_text.isdigit():
                    raise ValueError(f"Invalid CID or row termination in {archive} at row {rows + 1}")
                cid = int(cid_text)
                if cid <= last_cid:
                    raise ValueError(f"Unordered or repeated CID in {archive} at row {rows + 1}")
                if rows == 0:
                    first_cid = cid
                last_cid = cid
                cid_hash.update(cid_text + b"\n")
                rows += 1
                decoded_bytes += len(line)
                malformed += not process(cid, payload[:-1])
                if rows % 10_000_000 == 0:
                    print(f"{archive}: {rows:,} rows read", flush=True)
    if rows == 0 or "compressed_sha256" not in result:
        raise ValueError(f"Did not verify the complete gzip EOF for {archive}")
    return dict(result, rows=rows, malformed_payload_rows=malformed, decoded_bytes=decoded_bytes,
                first_cid=first_cid, last_cid=last_cid, ordered_cid_sha256=cid_hash.hexdigest(),
                gzip_eof_verified=True, strict_cid_order=True, seconds=round(time.monotonic() - started, 3))


def load_targets(pins, identify):
    import pyarrow.parquet as pq
    from rdkit import Chem

    label_path = mounted(pins["labels_ref"].split("/")[1], "labels.parquet")
    stock_path = mounted(pins["stock_ref"].split("/")[1], "e180_confirm_seal.json")
    stock_seal = checked(stock_path, pins["stock"])
    stock_file = stock_path.with_name("koushik_stock.csv")
    if (stock_seal["status"] != "sealed" or digest(label_path) != pins["labels"]
            or digest(stock_file) != stock_seal["files"]["koushik_stock.csv"]):
        raise ValueError("Frozen E18057 labels or original candidate ranks changed")
    stock = rankings(stock_file.read_bytes())
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_key", "truth_smiles"]).to_pylist()
    if len(labels) != 57 or {row["molecule_id"] for row in labels} != stock.keys():
        raise ValueError("Unexpected E18057 case roster")
    los_result = checked(mounted(pins["los_ref"].split("/")[1], "los_e180_membership_result.json"), pins["los"])
    los_ids = set(los_result["matched_query_ids"])
    if (los_result["status"] != "audited" or los_result["cases"] != 57
            or los_result["targets_seal_sha256"] != pins["los_targets"]
            or len(los_ids) != 43 or not los_ids <= stock.keys()):
        raise ValueError("Unexpected frozen LOTS witness roster")

    truth_by_id, prefix_owners, stock_ranks = {}, defaultdict(set), {}
    for row in labels:
        case_id, smiles = row["molecule_id"], row["truth_smiles"]
        truth = identify(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or truth is None or truth[0] != row["truth_key"]:
            raise ValueError("Reference identity does not reproduce the sealed competition key")
        prefixes = {Chem.MolToInchiKey(mol)[:14], truth[0]}
        if any(re.fullmatch(r"[A-Z]{14}", prefix) is None for prefix in prefixes):
            raise ValueError("Invalid reference connectivity prefix")
        for prefix in prefixes:
            prefix_owners[prefix.encode("ascii")].add(case_id)
        truth_by_id[case_id] = truth
        stock_ranks[case_id] = next((i for i, s in enumerate(stock[case_id], 1) if identify(s) == truth), 0)
    stock_hits = {case_id for case_id, rank in stock_ranks.items() if rank}
    if len(stock_hits) != 1 or len(los_ids - stock_hits) != 42:
        raise ValueError("The original list or frozen LOTS overlap has changed")
    return truth_by_id, prefix_owners, stock_ranks, los_ids


def audit(out, pins):
    import requests
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    started = time.monotonic()
    identify = identity_function()
    truths, prefixes, stock, los_ids = load_targets(pins, identify)
    nominated, verified, nomination_counts = {}, defaultdict(list), Counter()
    seen_cids, bad_joined_cids, nonidentical_cids = set(), set(), set()
    key_format = re.compile(rb"[A-Z]{14}-[A-Z]{10}-[A-Z]")

    def read_key(cid, payload):
        inchi, tab, key = payload.rpartition(b"\t")
        if not tab or not inchi.startswith(b"InChI=1S/") or key_format.fullmatch(key) is None:
            return False
        owners = prefixes.get(key[:14])
        if owners:
            nominated[cid] = owners
            nomination_counts.update(owners)
        return True

    def read_smiles(cid, payload):
        valid = bool(payload) and b"\t" not in payload
        owners = nominated.get(cid)
        if owners:
            seen_cids.add(cid)
            try:
                structure = identify(payload.decode("ascii")) if valid else None
            except UnicodeDecodeError:
                structure = None
            if structure is None:
                bad_joined_cids.add(cid)
            elif matches := [case_id for case_id in owners if structure == truths[case_id]]:
                for case_id in matches:
                    verified[case_id].append(cid)
            else:
                nonidentical_cids.add(cid)
        return valid

    with requests.Session() as session:
        metas = {name: snapshot(session, name) for name in ARCHIVES}
        sources = {INCHI_ARCHIVE: scan_ordered(session, INCHI_ARCHIVE, metas[INCHI_ARCHIVE], read_key),
                   SMILES_ARCHIVE: scan_ordered(session, SMILES_ARCHIVE, metas[SMILES_ARCHIVE], read_smiles)}
        if {name: snapshot(session, name) for name in ARCHIVES} != metas:
            raise ValueError("Official PubChem archives changed during the audit")

    rows = [dict(molecule_id=case_id, stock_rank=stock[case_id], lots_exact_witness=case_id in los_ids,
                 prefix_candidate_cids=nomination_counts[case_id], pubchem_cids=verified[case_id])
            for case_id in sorted(truths)]
    missed = [row for row in rows if not row["stock_rank"]]
    groups = {"all": rows, "original_top25_misses": missed,
              "original_top25_misses_with_lots_witness": [row for row in missed if row["lots_exact_witness"]]}
    matched = {cid for row in rows for cid in row["pubchem_cids"]}
    if len(matched) + len(bad_joined_cids) + len(nonidentical_cids) != len(seen_cids):
        raise ValueError("Joined CID dispositions do not reconcile")
    joined = dict(nominated=len(nominated), joined=len(seen_cids), missing_smiles_cids=len(nominated) - len(seen_cids),
                  failed_metric_identity=len(bad_joined_cids), metric_identity_different=len(nonidentical_cids),
                  metric_identity_matched=len(matched))
    result = dict(status="audited", scope="Retrospective single-source coverage lower bound. The raw or metric InChIKey "
                  "prefix is a nomination filter and can miss alternate tautomers or rows without a CID join. Each reported "
                  "witness independently reproduces the competition structure identity from the official CID SMILES. "
                  "No candidate ranks, hidden spectra, source licensing determination, or leaderboard scores are measured.",
                  attribution="PubChem, U.S. National Library of Medicine",
                  sources=sources, pins=pins, join=joined,
                  groups={name: dict(cases=len(group), pubchem_witnesses=sum(bool(row["pubchem_cids"]) for row in group))
                          for name, group in groups.items()}, rows=rows, seconds=round(time.monotonic() - started, 3))
    emit(out / RESULT, result)
    print(json.dumps(dict(groups=result["groups"], join=joined)), flush=True)


def build(out):
    refs = ROOT / "data/references"
    e180 = json.loads((refs / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    los = json.loads((refs / "075-e180-los-membership-2026-11-28.json").read_bytes())
    if (e180["gpu"]["status"] != "COMPLETE" or e180["result"]["cases"] != 57 or los["status"] != "AUDITED"
            or los["scan_status"] != "COMPLETE" or los["targets_seal"]["labels_sha256"] != e180["labels_sha256"]
            or los["targets_seal"]["stock_seal_sha256"] != e180["gpu"]["seal_sha256"]):
        raise ValueError("Require the sealed 57-query original predictions and LOTS coverage result")
    pins = dict(labels_ref=e180["selection"], labels=e180["labels_sha256"], stock_ref=e180["gpu"]["ref"],
                stock=e180["gpu"]["seal_sha256"], los_ref=los["scan"], los=los["result_sha256"],
                los_targets=los["targets_seal_sha256"])
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = (
        functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "digest", "emit", "mounted")),
        functions(HERE / "npx_head_protection.py", ("rankings",)),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",)),
    )
    constants = ("BASE", "INCHI_ARCHIVE", "SMILES_ARCHIVE", "ARCHIVES", "RESULT")
    runtime = "\n\n".join((
        "import csv,gzip,io,json,re,subprocess,sys,time\nfrom collections import Counter,defaultdict\n"
        "from contextlib import closing\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
        "from io import StringIO\nfrom pathlib import Path\ninputs=Path('/kaggle/input')",
        common["METRIC_BOOTSTRAP"],
        "\n".join(f"{name}={globals()[name]!r}" for name in constants),
        *helpers, *(getsource(method) for method in (snapshot, archive_chunks, ChunkReader, scan_ordered, load_targets, audit)),
        f"audit(Path('/kaggle/working'),{pins!r})",
    ))
    compile(runtime, SLUG, "exec")
    mounts = [pins["labels_ref"], pins["stock_ref"], pins["los_ref"]]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=True, docker_image=common["IMAGE"],
                    competition_sources=[], dataset_sources=[common["WHEEL"]], kernel_sources=mounts)
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=mounts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
