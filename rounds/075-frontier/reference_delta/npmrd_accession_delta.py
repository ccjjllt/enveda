"""Freeze recent public NP-MRD accession coverage for the five existing anonymous isolates."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from time import sleep


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "zhuating"
SLUG = "enveda-075-npmrd-accession-delta"
SITE = "https://np-mrd.org"
CUTOFF = 350000
ISO_SHA = "5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5"
SIN_SHA = "6d0a7e272a33380db8d0df2a62bba02d848406bcab9f5a70f1df6abf5de0fd20"
P = 1.007276466621
WATER = 18.010564684
SHIFTS = {"[M+H]+": P, "[M-H]-": -P, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
          "[M+NH4]+": 18.033823, "[M-H2O+H]+": P-WATER, "[M-2H2O+H]+": P-2*WATER,
          "[M-H2O-H]-": -P-WATER}


def digest(blob):
    return sha256(blob).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def query_windows(sin, iso):
    inputs = (json.loads(sin), json.loads(gzip.decompress(iso)))
    groups = defaultdict(list)
    counts = []
    for i, rows in enumerate(inputs):
        for row in rows:
            q = row["molecule_id"] if i == 0 else row["query_id"]
            s = row["spectrum_id"] if i == 0 else row["scan_id"]
            adduct = row["adduct"] if i == 0 else row["ion_type"]
            mz = float(row["precursor_mz"])
            mass = mz - SHIFTS[adduct]
            groups[q].append(dict(scan=s, adduct=adduct, neutral=mass,
                                  narrow=[mass / (1 + 4.6e-6), mass / (1 - 3e-6)],
                                  wide=[mass / (1 + 10e-6), mass / (1 - 10e-6)]))
        counts.append(len(rows))
    if counts != [7, 3] or len(groups) != 5 or len({s["scan"] for v in groups.values() for s in v}) != 10:
        raise ValueError("Original anonymous precursor roster differs")
    return dict(groups)


def browse(body):
    from bs4 import BeautifulSoup

    doc = BeautifulSoup(body, "html.parser")
    for table in doc.find_all("table"):
        header = table.find("thead")
        if header and "Monoisotopic Mass" in header.get_text(" ", strip=True):
            break
    else:
        raise ValueError("Public catalog table and monoisotopic column unavailable")
    rows = []
    for tr in table.tbody.find_all("tr", recursive=False):
        cells = tr.find_all("td", recursive=False)
        if len(cells) < 5:
            raise ValueError("Unexpected natural product table layout")
        anchor = cells[0].find("a", href=True)
        if anchor is None or not re.fullmatch(r"(?:https://np-mrd.org)?/natural_products/NP\d{7}", anchor["href"]):
            raise ValueError("Unexpected public catalog accession link")
        key = anchor["href"].rsplit("/", 1)[-1]
        weights = re.findall(r"\b(\d+(?:\.\d+)?)\s*Da\b", " ".join(t.get_text(" ", strip=True) for t in cells[3:-1]))
        mono = float(weights[-1]) if len(weights) == 2 else None
        rows.append((key, mono))
    if not rows:
        raise ValueError("Empty accession page before reaching the old export boundary")
    return rows


def card(body, accession):
    text = body.decode("utf-8")
    fields = dict(re.findall(r"^>\s+<([A-Z_]+)>[^\S\r\n]*\r?\n([^\r\n]+)", text, flags=re.MULTILINE))
    if fields["DATABASE_ID"] != accession or fields["DATABASE_NAME"] != "NP-MRD" or not text.rstrip().endswith("$$$$"):
        raise ValueError("Unexpected structure card identity or file record")
    return dict(accession=accession, exact_mass=float(fields["EXACT_MASS"]), smiles=fields["SMILES"],
                raw_inchikey=fields["INCHI_KEY"], formula=fields["FORMULA"], sdf_sha256=digest(body))


def collect(out, groups):
    import requests

    def get(path, params=None):
        for attempt in range(3):
            sleep(1 + attempt * 2)
            try:
                response = session.get(SITE + path, params=params, timeout=25)
                response.raise_for_status()
                return response.content
            except requests.RequestException:
                if attempt == 2:
                    raise

    page_pins, inventory, selected = [], {}, {}
    last = None
    selection = {q: [] for q in groups}
    with requests.Session() as session:
        session.headers["User-Agent"] = "Public natural-product accession inventory (single-worker research notebook)"
        for page in range(1, 241):
            body = get("/natural_products", {"c": "np_mrd_id", "d": "down", "page": page})
            rows = browse(body)
            ids = [int(a[2:]) for a, _ in rows]
            if (ids != sorted(set(ids), reverse=True)) or (last is not None and ids[0] >= last):
                raise ValueError("Public accession pagination was not strictly descending")
            last = ids[-1]
            page_pins.append(dict(page=page, sha256=digest(body), first=rows[0][0], last=rows[-1][0]))
            inventory.update((key, m) for key, m in rows if int(key[2:]) > CUTOFF)
            if last <= CUTOFF:
                break
            if page % 10 == 0:
                print(f"Catalog pages {page}, accessions {len(inventory)}", flush=True)
        else:
            raise ValueError("Fixed discovery window did not reach the old release boundary")
        for key, value in inventory.items():
            if value is None:
                continue
            # The table reports masses at five decimal places. A 5 µDa pad retains boundary rows.
            if not any(a - .000005 <= value <= b + .000005 for v in groups.values() for t in v for a, b in (t["wide"],)):
                continue
            entry = card(get(f"/structures/natural_products/{key}/download.sdf"), key)
            if abs(entry["exact_mass"] - value) > .00005:
                raise ValueError("Browse and SDF source disagree on monoisotopic mass")
            selected[key] = entry
            for q, scans in groups.items():
                m = entry["exact_mass"]
                wide = [r["scan"] for r in scans if r["wide"][0] <= m <= r["wide"][1]]
                narrow = [r["scan"] for r in scans if r["narrow"][0] <= m <= r["narrow"][1]]
                if wide:
                    selection[q].append(dict(accession=key, native_scans=narrow, widened_scans=wide))
    listings = encode(inventory)
    output = encode(dict(ranges=groups, candidate_cards=selected, windows=selection))
    (out / "npmrd_delta_metadata.json").write_bytes(listings)
    (out / "npmrd_delta_candidates.json").write_bytes(output)
    receipt = dict(status="sealed", cases=len(groups), scans=sum(map(len, groups.values())),
                   accession_exclusive_floor=CUTOFF, catalog=SITE + "/natural_products?c=np_mrd_id&d=down",
                   source_terms=SITE + "/about", license="CC-BY-NC-4.0", uses_hidden_test=False,
                   query_hashes={"sinularia": SIN_SHA, "two_other_isolates": ISO_SHA}, pages=page_pins,
                   catalog_rows=len(inventory), catalog_missing_monoisotopic_mass=sum(v is None for v in inventory.values()),
                   cards_in_any_widened_window=len(selected), metadata_sha256=digest(listings), candidates_sha256=digest(output))
    (out / "npmrd_delta_seal.json").write_bytes(encode(receipt))


def build(sinularia, out):
    from inspect import getsource

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    iso = (ROOT / "artifacts/075-frontier/pure-isolates-2026/blind/blind_spectra.json.gz").read_bytes()
    sin = sinularia.read_bytes()
    if digest(iso) != ISO_SHA or digest(sin) != SIN_SHA:
        raise ValueError("Requires exactly the original anonymous acquisition files")
    data = [common["pack"](raw) for raw in (sin, iso)]
    names = ("SITE", "CUTOFF", "ISO_SHA", "SIN_SHA", "SHIFTS")
    source = "\n\n".join(getsource(fn) for fn in (digest, encode, query_windows, browse, card, collect))
    constants = "\n".join(f"{name} = {globals()[name]!r}" for name in names)
    runner = f"""import base64,gzip,json,re,zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import sleep
{constants}
{source}
raw=[zlib.decompress(base64.b64decode(b)) for b,pin in {data!r}]
if tuple(map(digest,raw)) != (SIN_SHA,ISO_SHA):
    raise ValueError('Frozen query hash changed')
collect(Path('/kaggle/working'), query_windows(*raw))
"""
    compile(runner, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    config = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                  is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sinularia", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    build(**vars(parser.parse_args()))
