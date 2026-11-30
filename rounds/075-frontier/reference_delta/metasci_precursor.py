"""Bind author-labeled MetaSci chemical standards to independent timsTOF acquisition data."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
from tempfile import TemporaryDirectory
import time
from urllib.parse import quote

import requests


DATASET = "MSV000101494"
INDEX_SHA = "0a2fd6b8ca29507e2bd6882bcaebde60f8b0d335d5c19dfaf24ec965f918d05b"
DOI = "10.25345/C5C53FF5D"
PROTON = 1.007276466621
FRAMES = tuple(f"CE {plate} - Pro 2 PASEF {mode}"
               for plate in ("7.1", "7.2", "8.1", "8.2") for mode in ("NEG", "Pos"))
MASS_PPM = 10.
SECONDS = 2.
FILE_LIMIT = 20_000_000


def digest(raw):
    return sha256(raw).hexdigest()


def fetch(session, path):
    official = "https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile"
    proxy = "https://massiveproxy.gnps2.org/massiveproxy/" + DATASET + "/" + quote(path)
    descriptor = "f." + DATASET + "/" + path
    for url, params in ((official, {"file": descriptor, "forceDownload": "true"}), (proxy, None)):
        try:
            with session.get(url, params=params, timeout=(15, 35), stream=True) as response:
                response.raise_for_status()
                if int(response.headers.get("Content-Length", 0)) > FILE_LIMIT:
                    raise ValueError("Author file exceeds the fixed pilot byte limit")
                parts = []
                total = 0
                for part in response.iter_content(131072):
                    parts.append(part)
                    total += len(part)
                    if total > FILE_LIMIT:
                        raise ValueError("Author file exceeds the fixed pilot byte limit")
                raw = b"".join(parts)
                if raw.lstrip().startswith((b"<!DOCTYPE", b"<html", b"<!doctype")):
                    raise ValueError("Author endpoint returned HTML rather than the requested file")
                return raw
        except (ValueError, requests.RequestException):
            continue
    raise RuntimeError(f"Both public file endpoints failed for {path}")


def parse_mgf(raw, sign):
    rows = defaultdict(list)
    fields, peaks = {}, []
    for line in raw.decode("utf-8-sig").splitlines():
        text = line.strip()
        if text == "BEGIN IONS":
            fields, peaks = {}, []
        elif text == "END IONS":
            if fields.get("CHARGE") != "1" + sign or len(peaks) < 4:
                continue
            key = (fields["SCANS"], float(fields["PEPMASS"].split()[0]), float(fields["RTINSECONDS"]))
            rows[key].append(tuple(sorted(peaks)))
        elif "=" in text:
            key, _, value = text.partition("=")
            fields[key] = value
        elif re.match(r"^[0-9]", text):
            mz, intensity, *_ = text.split()
            mz, intensity = float(mz), float(intensity)
            if mz > 0 and intensity > 0:
                peaks.append((mz, intensity))
    return rows


def pubchem_property_url(name):
    path = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(name, safe="")
    return path + "/property/ConnectivitySMILES,MolecularFormula,InChIKey/JSON"


def pubchem_structure_record(row, formula):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    smiles = row.get("ConnectivitySMILES") or row.get("CanonicalSMILES")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
            or row["MolecularFormula"] != formula or CalcMolFormula(mol) != formula):
        return None
    key = Chem.MolToInchiKey(mol)[:14]
    return (key, int(row["CID"]), smiles, mol) if key == row["InChIKey"][:14] else None


def public_structure(session, name, formula):
    path = pubchem_property_url(name)
    for _ in range(3):
        time.sleep(.25)
        try:
            response = session.get(path, timeout=15)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            records = response.json()["PropertyTable"]["Properties"]
            break
        except (requests.RequestException, KeyError, ValueError):
            continue
    else:
        return None
    choices = {}
    for row in records:
        structure = pubchem_structure_record(row, formula)
        if structure is None:
            continue
        key, cid, smiles, _ = structure
        choices[key] = (cid, smiles)
    if len(choices) != 1:
        return None
    key, (cid, smiles) = next(iter(choices.items()))
    return dict(key=key, cid=cid, smiles=smiles, source=path)


def tdf_events(blob):
    with TemporaryDirectory() as area:
        raw = Path(area, "analysis.tdf")
        raw.write_bytes(blob)
        with sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True) as db:
            return db.execute(
                "SELECT DISTINCT p.Id, p.MonoisotopicMz, f.Time, p.Charge, k.IsolationMz "
                "FROM Precursors p JOIN Frames f ON p.Parent=f.Id "
                "JOIN PasefFrameMsMsInfo k ON k.Precursor=p.Id "
                "WHERE p.MonoisotopicMz IS NOT NULL AND p.MonoisotopicMz>0").fetchall()


def raw_match(events, mz, rt, mode):
    close = {pid: (mass, t, charge, isolation) for pid, mass, t, charge, isolation in events
             if abs(mass - mz) <= MASS_PPM * 1e-6 * mz and abs(t - rt) <= SECONDS}
    exact_charge = {pid: x for pid, x in close.items() if x[2] in (-1, 1)}
    details = dict(within_both_tolerances=len(close), assigned_singly_charged=len(exact_charge),
                   nearby=[dict(id=pid, mz=m, rt=t, charge=c, isolation_mz=window)
                           for pid, (m, t, c, window) in sorted(close.items())])
    mass_window = [abs(t - rt) for _, mass, t, _, _ in events if abs(mass - mz) <= MASS_PPM * 1e-6 * mz]
    time_window = [abs(mass - mz) / mz * 1e6 for _, mass, t, _, _ in events if abs(t - rt) <= SECONDS]
    details.update(nearest_rt_in_10ppm_s=min(mass_window, default=None), nearest_mz_in_2s_ppm=min(time_window, default=None))
    if mode == "synchronized":
        # One event must match the narrowly timed acquisition and the exported
        # measured mass. Named standards and theoretical masses do not enter.
        synchronized = {pid: x for pid, x in exact_charge.items()
                        if abs(x[1] - rt) <= .25 and abs(x[0] - mz) <= .5e-6 * mz}
        details["synchronized_event_ids"] = sorted(synchronized)
        return synchronized if len(synchronized) == 1 else {}, details
    if mode == "assigned":
        return exact_charge if len(exact_charge) == 1 else {}, details
    compatible = {pid: x for pid, x in close.items() if x[2] in (None, 0, -1, 1)}
    # Repeated PASEF events may come from one measured peak. Their full mass span
    # must be within 0.5 ppm; two separated raw mass clusters are not merged.
    if compatible:
        values = [row[0] for row in compatible.values()]
        if max(values) - min(values) <= .5e-6 * mz:
            return compatible, details
    return {}, details


def run(out, frames, raw_mode="assigned"):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected RDKit used for identity and formula controls")
    session = requests.Session()
    query, labels, manifests = {}, {}, {}
    structures = {}
    for dataset in frames:
        sign = "-" if dataset.endswith("NEG") else "+"
        cpath = f"search/Search Engine Files/{dataset}.csv"
        mpath = f"peak/Peak List Files/{dataset}.mgf"
        try:
            search, mgf = fetch(session, cpath), fetch(session, mpath)
        except RuntimeError as exc:
            manifests[dataset] = {"status": "download_failure", "reason": str(exc)}
            continue
        search_rows = list(csv.DictReader(io.StringIO(search.decode("utf-8-sig"))))
        scans = parse_mgf(mgf, sign)
        manifest = manifests[dataset] = dict(status="acquired", author_csv=cpath, author_mgf=mpath,
                                             csv_sha256=digest(search), mgf_sha256=digest(mgf),
                                             author_buckets=len(search_rows), distinct_scan_keys=len(scans))
        if not search_rows:
            continue
        cols = list(search_rows[0])
        sample = [c for c in cols if "chemical exposome" in c.lower()]
        blanks = [c for c in cols if "blank" in c.lower()]
        if len(sample) != 1 or not blanks or not set(("m/z", "RT", "Name", "Formula", "Bucket label")) <= set(cols):
            manifest["status"] = "unresolved_dispensing_layout"
            manifest["columns"] = cols
            continue
        sample = sample[0]
        tpath = f"raw/Raw Data Files/{sample}.d/analysis.tdf"
        try:
            acquisition = fetch(session, tpath)
            events = tdf_events(acquisition)
            manifest.update(raw_sqlite=tpath, raw_sqlite_sha256=digest(acquisition), raw_precursor_events=len(events))
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            events = []
            manifest.update(raw_sqlite=tpath, raw_read_error=str(exc))
        outcomes = Counter()
        raw_diagnostics = []
        buckets = []
        for row in search_rows:
            name, formula = (row[n].strip() for n in ("Name", "Formula"))
            if not name or not formula:
                outcomes["annotation_missing"] += 1
                continue
            try:
                mz, rt = float(row["m/z"]), 60 * float(row["RT"])
                signal = float(row[sample] or 0.)
                background = max(float(row[b] or 0.) for b in blanks)
            except ValueError:
                outcomes["invalid_bucket"] += 1
                continue
            if not signal > 0 or signal < 5 * background:
                outcomes["blank_or_absent"] += 1
                continue
            candidates = [key for key in scans if abs(key[1]-mz) <= MASS_PPM*1e-6*mz and abs(key[2]-rt) <= SECONDS]
            rowkey = (row["Bucket label"], name, formula, mz, rt)
            buckets.append((rowkey, row, candidates))
        conflicts = Counter(scan for _, _, choices in buckets for scan in choices)
        for rowkey, row, offered in buckets:
            _, name, formula, csv_mz, csv_rt = rowkey
            if len(offered) != 1 or conflicts[offered[0]] != 1:
                outcomes["missing_or_ambiguous_mgf_link"] += 1
                continue
            scan, mz, rt = offered[0]
            raw, audit = raw_match(events, mz, rt, raw_mode)
            raw_diagnostics.append(dict(bucket=rowkey[0], mz=mz, rt=rt, **audit))
            if not raw:
                outcomes["missing_or_ambiguous_raw_precursor"] += 1
                continue
            if (name, formula) not in structures:
                structures[name, formula] = public_structure(session, name, formula)
            structure = structures[name, formula]
            if structure is None:
                outcomes["public_structure_missing_or_ambiguous"] += 1
                continue
            theoretical = CalcExactMolWt(Chem.MolFromSmiles(structure["smiles"])) + (PROTON if sign == "+" else -PROTON)
            if abs(theoretical-mz) > 20e-6*mz:
                outcomes["outside_supported_proton_exchange_adduct"] += 1
                continue
            raw_mz = median(x[0] for x in raw.values())
            raw_rt = median(x[1] for x in raw.values())
            isolation = median(x[3] for x in raw.values())
            mid = "m_" + digest((DATASET + "/" + structure["key"]).encode())[:20]
            sid = "s_" + digest((dataset + "/" + scan + "/" + str(mz) + "/" + str(rt)).encode())[:20]
            strongest = max(set(scans[offered[0]]), key=lambda x: (len(x), x))
            peak_masses, intensities = map(list, zip(*strongest))
            maximum = max(intensities)
            query[sid] = dict(molecule_id=mid, spectrum_id=sid, precursor_mz=raw_mz, adduct="[M+H]+" if sign=="+" else "[M-H]-",
                              ionization_mode="positive" if sign=="+" else "negative", instrument_type="timsTOF",
                              ms2_mzs=peak_masses, ms2_normalized_intensities=[x/maximum for x in intensities])
            labels[sid] = dict(molecule_id=mid, spectrum_id=sid, name=name, formula=formula, kegg=row.get("KEGG"),
                               structure=structure, m_z_theory=theoretical, mz_raw=raw_mz, mz_mgf=mz, mz_author=csv_mz,
                               ppm_raw=(raw_mz-theoretical)*1e6/theoretical, ppm_mgf=(mz-theoretical)*1e6/theoretical,
                               ppmdiff_mgf_author=(mz-csv_mz)*1e6/csv_mz, raw_rt=raw_rt, mgf_rt=rt, csv_rt=csv_rt,
                               raw_precursor_ids=sorted(raw), isolation_mz=isolation, source_plate=dataset, sample=sample,
                               spectra_in_scan=len(set(scans[offered[0]])))
            outcomes["accepted"] += 1
        manifest.update(outcomes=dict(outcomes), raw_match_diagnostics=raw_diagnostics)
    qblob = (json.dumps(list(query.values()), separators=(",", ":"), allow_nan=False)+"\n").encode()
    lblob = (json.dumps(list(labels.values()), separators=(",", ":"), allow_nan=False)+"\n").encode()
    (out/"metasci_anonymous_queries.json").write_bytes(qblob)
    (out/"metasci_author_labels.json").write_bytes(lblob)
    report = dict(status="sealed" if query else "no_unambiguous_rows", dataset=DATASET, doi=DOI, license="CC0-1.0",
                  file_index_sha256=INDEX_SHA, selected_files=frames, source_files=manifests, spectra=len(query),
                  molecules=len({r["molecule_id"] for r in query.values()}), query_sha256=digest(qblob),
                  label_sha256=digest(lblob), raw_match=raw_mode,
                  design="At least fivefold over the matched blank. Mutually unique 10 ppm x 2 s CSV/MGF linkage and one raw monoisotopic precursor feature. PubChem name plus exact author formula resolve a single connectivity. Only singly protonated/deprotonated cases are retained. One fixed highest-peak spectrum per scan key.")
    (out/"metasci_precursor_seal.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-positive-only", action="store_true")
    cli.add_argument("--raw-match", choices=("assigned", "cluster", "synchronized"), default="assigned")
    args = cli.parse_args()
    run(Path("/kaggle/working"), FRAMES[1:2] if args.first_positive_only else FRAMES, args.raw_match)
