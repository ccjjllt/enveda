"""Qualify MetaSci author structures against matched MGF exports and vendor precursors."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import ftplib
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
import sqlite3
from ssl import create_default_context
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import requests


SLUG = 'zhuating/enveda-075-metasci-peak-qualification'
STRUCTURE = 'zhuating/enveda-075-metasci-author-structure/1'
INVENTORY = 'zhuating/enveda-075-metasci-small-author-tables/1'
STRUCTURE_SEAL = 'metasci_author_structure.json'
STRUCTURE_ROWS = 'metasci_author_structure_rows.json'
INVENTORY_SEAL = 'metasci_author_small_tables.json'
LEADS = 'metasci_author_small_tables_leads.json'
REPORT = 'metasci_peak_qualification.json'
QUERIES = 'metasci_peak_qualification_queries.json'
LABELS = 'metasci_peak_qualification_labels.json'
RAW_ROOT = 'raw/Raw Data Files/'
MAX_SAMPLES = 6
MAX_FILE_BYTES = 24_000_000
MAX_TRANSFER_BYTES = 110_000_000
MIN_INTERVAL = 2.0
INSTRUMENT_KEYS = ('InstrumentName', 'InstrumentType', 'InstrumentDescription')
MASS_PPM = 10.
SECONDS = 2.
ADDUCTS = {'[M+H]+': 1.007276466621, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158}
ANCHOR_MGF_SHA = 'a3a321372922c9348a4abb86fe7a5d2321f1aff9066dde2bf60cf90c46c748dc'
ANCHOR_TDF_SHA = '2be2563091d6cabe0246dfc037280e5e1401bc47109740e4b5216ba438b6167d'
CONFLICT_POLICY = ('Every blank-supported author row participates in the bidirectional 10 ppm/2 s CSV-MGF '
                   'and unique 0.5 ppm/0.25 s vendor precursor joins, before PubChem resolution and adduct checking.')


def mount_json(inputs, source, name, pin):
    slug = source.split('/')[1]
    matches = [p for p in inputs.rglob(name) if slug in p.parts]
    if len(matches) != 1:
        raise ValueError('the exact same-owner MetaSci source mount is required')
    path = matches[0]
    if path.stat().st_size > 3_000_000:
        raise ValueError('published author metadata exceeds its bound')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError('mounted MetaSci author artifact changed')
    return json.loads(raw)


def author_key(row):
    return tuple(row[key] for key in ('stem', 'sample_column', 'identity_sha256', 'bucket',
                                     'author_mz', 'author_rt', 'csv_sha256',
                                     'sample_signal', 'maximum_blank_signal'))


def structure_rows(inputs, pins):
    inv = mount_json(inputs, INVENTORY, INVENTORY_SEAL, pins['inventory'])
    manifest = mount_json(inputs, STRUCTURE, STRUCTURE_SEAL, pins['structure'])
    if (inv['accession'], inv['status'], inv['anchor_verified'], inv['leads']['sha256'],
            manifest['accession'], manifest['license'], manifest['source_ref'], manifest['source_leads_sha256'],
            manifest['source_inventory_sha256'], manifest['rows'], manifest['competition_submission']) != (
            ACCESSION, 'inventoried', True, pins['leads'], ACCESSION, 'CC0-1.0', INVENTORY, pins['leads'],
            pins['inventory'], dict(file=STRUCTURE_ROWS, sha256=pins['rows']), False):
        raise ValueError('pinned author structure and source lineage disagree')
    leads = mount_json(inputs, INVENTORY, LEADS, pins['leads'])
    rows = mount_json(inputs, STRUCTURE, STRUCTURE_ROWS, pins['rows'])
    if (manifest['status'] not in ('resolved_author_labels', 'partial') or not rows
            or (len(leads), len(rows)) != (inv['named_blank_supported_rows'], manifest['qualified_author_rows'])):
        raise ValueError('pinned source row counts changed')
    if any(row['csv_sha256'] != inv['tables'][row['stem']]['sha256'] or inv['tables'][row['stem']]['status'] != 'parsed'
           or not all(isfinite(row[k]) for k in ('author_mz', 'author_rt', 'sample_signal', 'maximum_blank_signal'))
           or row['author_mz'] <= 0 or row['author_rt'] < 0 or row['sample_signal'] <= 0
           or not 0 <= 5 * row['maximum_blank_signal'] <= row['sample_signal'] for row in leads):
        raise ValueError('a source author row failed its blank and transport evidence checks')
    by_key = {}
    for row in rows:
        key = author_key(row)
        identity = row['inchikey14']
        mass = row['neutral_exact_mass']
        if (not re.fullmatch('[A-Z]{14}', identity) or not isfinite(mass) or mass <= 0
                or type(row['pubchem_cid']) is not int or row['pubchem_cid'] <= 0 or not row['canonical_smiles']):
            raise ValueError('invalid pinned resolved structure row')
        if key in by_key and by_key[key] != row:
            raise ValueError('disagreeing structures for one author row')
        by_key[key] = row
    if by_key.keys() - {author_key(row) for row in leads}:
        raise ValueError('a resolved structure is not backed by a pinned author row')
    return leads, by_key, inv['tables'], manifest


def exact_index(raw):
    _, found, payload = raw.decode('utf-8').partition('var dataset_files = ')
    if not found:
        raise ValueError('public file index is missing its structured author catalogue')
    rows, _ = json.JSONDecoder().raw_decode(payload.lstrip())
    indexed = {}
    prefix = f'f.{ACCESSION}/'
    for row in rows['row_data']:
        desc, size = row.get('file_descriptor', ''), row.get('size')
        if row.get('type') != 'File' or not desc.startswith(prefix) or type(size) is not int or size <= 0:
            continue
        path = desc.removeprefix(prefix)
        if not (path.startswith(MGF_ROOT) and path.endswith('.mgf')
                or path.startswith(RAW_ROOT) and path.endswith('.d/analysis.tdf')):
            continue
        if path in indexed and indexed[path] != size:
            raise ValueError('conflicting published file lengths')
        indexed[path] = size
    return indexed


def choose_adduct(mz, mass):
    matched = [label for label, increment in ADDUCTS.items()
               if abs(mz - (mass + increment)) <= 20.e-6 * mz]
    return matched[0] if len(matched) == 1 else None


def sample_plan(leads, resolved, tables, sources):
    by_plate = defaultdict(list)
    for row in leads:
        by_plate[row['stem']].append(row)
    plan, blocks = {}, Counter()
    for stem, rows in sorted(by_plate.items()):
        samples = {row['sample_column'] for row in rows}
        if (len(samples) != 1 or not POSITIVE.search(stem) or not PRO2.search(stem)
                or any(row['csv_sha256'] != tables[stem]['sha256'] for row in rows)):
            blocks['unresolved_sample_or_source'] += 1
            continue
        sample, = samples
        if PurePosixPath(sample).name != sample or not re.fullmatch(r'[^/\\\r\n\x00]+', sample):
            raise ValueError('invalid sample basename in the author table')
        mgf = tables[stem]['mgf']
        if mgf != MGF_ROOT + stem + '.mgf':
            raise ValueError('spectrum file does not match the pinned author filename')
        raw = f'{RAW_ROOT}{sample}.d/analysis.tdf'
        if mgf not in sources or raw not in sources:
            blocks['exact_author_mgf_or_vendor_db_not_indexed'] += 1
            continue
        if max(sources[mgf], sources[raw]) > MAX_FILE_BYTES:
            blocks['file_over_budget'] += 1
            continue
        opportunities = {item['inchikey14'] for row in rows if (item := resolved.get(author_key(row))) is not None
                         and choose_adduct(row['author_mz'], item['neutral_exact_mass']) == '[M+H]+'}
        if not opportunities and stem != CE_FIRST:
            blocks['no_resolved_protonated_author_mass'] += 1
            continue
        plan[stem] = dict(mgf=mgf, raw=raw, sample=sample, opportunities=opportunities,
                          sizes=[sources[mgf], sources[raw]], group=stem.split()[0])
    selected, seen, groups, remaining = [], set(), set(), MAX_TRANSFER_BYTES
    while plan and len(selected) < MAX_SAMPLES:
        fitting = {stem: item for stem, item in plan.items() if sum(item['sizes']) <= remaining}
        if not fitting:
            break
        stem = CE_FIRST if CE_FIRST in fitting else min(fitting, key=lambda stem: (
            fitting[stem]['group'] in groups, -len(fitting[stem]['opportunities'] - seen),
            -len(fitting[stem]['opportunities']), sum(fitting[stem]['sizes']), stem))
        item = plan.pop(stem)
        seen.update(item['opportunities'])
        groups.add(item['group'])
        remaining -= sum(item['sizes'])
        selected.append((stem, item, by_plate[stem]))
    return selected, dict(blocks), len(seen)


def vendor_rows(raw):
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'analysis.tdf'
        path.write_bytes(raw)
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('PRAGMA query_only = ON')
            cols = {row[1] for row in db.execute('PRAGMA table_info(PasefFrameMsMsInfo)')}
            frames = {row[1] for row in db.execute('PRAGMA table_info(Frames)')}
            energy = 'k.CollisionEnergy' if 'CollisionEnergy' in cols else 'NULL'
            polarity = 'f.Polarity' if 'Polarity' in frames else 'NULL'
            values = db.execute(f'SELECT DISTINCT p.Id,p.MonoisotopicMz,f.Time,p.Charge,k.IsolationMz,'
                                f'{energy},{polarity} FROM Precursors p JOIN Frames f ON p.Parent=f.Id '
                                'JOIN PasefFrameMsMsInfo k ON k.Precursor=p.Id WHERE p.MonoisotopicMz>0').fetchall()
            instrument = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='GlobalMetadata'").fetchone():
                instrument = {key: value for key, value in db.execute('SELECT Key,Value FROM GlobalMetadata')
                              if key in INSTRUMENT_KEYS}
    raw_matches = {(pid, mz, rt, charge, isolation) for pid, mz, rt, charge, isolation, _, _ in values
                   if type(pid) is int and all(isinstance(v, (int, float)) and isfinite(v) for v in (mz, rt, isolation))}
    acquisitions = defaultdict(lambda: (set(), set()))
    for pid, _, _, _, _, ev, sign in values:
        if isinstance(ev, (int, float)) and isfinite(ev) and ev > 0:
            acquisitions[pid][0].add(float(ev))
        if isinstance(sign, str) and sign in ('+', '-'):
            acquisitions[pid][1].add(sign)
    return sorted(raw_matches), acquisitions, instrument


def qualify_plate(stem, rows, resolved, records, events, acquisition, hashes):
    outcomes, adducts, links, queries, labels = Counter(), Counter(), {}, [], []
    for i, row in enumerate(rows):
        mz, rt = row['author_mz'], 60 * row['author_rt']
        links[i] = [key for key in records if all(isfinite(x) for x in key[1:])
                    and abs(key[1] - mz) <= MASS_PPM * 1.e-6 * mz and abs(key[2] - rt) <= SECONDS]
    scan_claims = Counter(scan for candidates in links.values() for scan in candidates)
    vendor = {}
    for i, candidates in links.items():
        if len(candidates) != 1 or scan_claims[candidates[0]] != 1:
            outcomes['missing_or_ambiguous_mgf_link'] += 1
            continue
        scan = candidates[0]
        vectors = {vec for vec in records[scan] if all(isfinite(x) and isfinite(y) for x, y in vec)}
        if len(vectors) != 1:
            outcomes['nonunique_mgf_peak_vector'] += 1
            continue
        matched, _ = raw_match(events, scan[1], scan[2], 'synchronized')
        if len(matched) != 1:
            outcomes['missing_or_ambiguous_vendor_precursor'] += 1
            continue
        pid, values = next(iter(matched.items()))
        vendor[i] = (scan, next(iter(vectors)), pid, values)
    vendor_claims = Counter(item[2] for item in vendor.values())
    for i, row in enumerate(rows):
        item = resolved.get(author_key(row))
        if item:
            adducts['author/' + (choose_adduct(row['author_mz'], item['neutral_exact_mass']) or 'unassigned')] += 1
        if i not in vendor:
            continue
        scan, peaks, pid, (mz, rt, charge, isolation) = vendor[i]
        if charge != 1 or vendor_claims[pid] != 1 or '-' in acquisition[pid][1]:
            outcomes['vendor_not_unique_positive_monoisotopic'] += 1
            continue
        if item is None:
            outcomes['author_structure_unresolved'] += 1
            continue
        adduct = choose_adduct(mz, item['neutral_exact_mass'])
        adducts['vendor/' + (adduct or 'unassigned')] += 1
        if adduct != '[M+H]+':
            outcomes['vendor_mass_does_not_support_protonation'] += 1
            continue
        mid = 'm_' + sha256(f'{ACCESSION}/{item["inchikey14"]}'.encode()).hexdigest()[:20]
        sid = 's_' + sha256(f'{ACCESSION}/{stem}/{scan!r}/{pid}'.encode()).hexdigest()[:20]
        peak_mz, intensity = map(list, zip(*peaks, strict=True))
        maximum = max(intensity)
        energies = sorted(acquisition[pid][0])
        query = dict(molecule_id=mid, spectrum_id=sid, precursor_mz=mz, adduct=adduct, ionization_mode='positive',
                     instrument_type='timsTOF', ms2_mzs=peak_mz, ms2_normalized_intensities=[v/maximum for v in intensity])
        queries.append(query)
        labels.append(dict(molecule_id=mid, spectrum_id=sid, name=item['name'], formula=item['formula'],
                           smiles=item['canonical_smiles'], inchikey14=item['inchikey14'], pubchem_cid=item['pubchem_cid'],
                           sample=row['sample_column'], plate=stem, bucket=row['bucket'], author_identity=row['identity_sha256'],
                           csv_sha256=row['csv_sha256'], source_sha256=hashes, author_mz=row['author_mz'], mgf_mz=scan[1],
                           mgf_rt_seconds=scan[2], author_rt_seconds=60 * row['author_rt'], vendor_rt_seconds=rt,
                           vendor_mz=mz, vendor_precursor_id=pid, vendor_isolation_mz=isolation,
                           vendor_collision_energies=energies, vendor_frame_polarities=sorted(acquisition[pid][1]),
                           query_export_ce='not_verified'))
        outcomes['accepted'] += 1
        outcomes['accepted_with_one_vendor_ce'] += len(energies) == 1
    return queries, labels, dict(outcomes), dict(adducts)


def write_payload(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return dict(file=path.name, sha256=sha256(raw).hexdigest())


def run(inputs, out, pins):
    leads, structures, tables, resolution = structure_rows(inputs, pins)
    indexed, select, blocked = None, [], {}
    issues, surveys, queries, labels = {}, {}, [], []
    try:
        with requests.Session() as session:
            index_raw = get(session, INDEX_URL, INDEX_CAP)
        indexed = sha256(index_raw).hexdigest()
        select, blocked, promising = sample_plan(leads, structures, tables, exact_index(index_raw))
    except (requests.RequestException, KeyError, ValueError) as error:
        issues['index'] = type(error).__name__
        promising = 0
    if select:
        try:
            last = None
            with closing(ftplib.FTP_TLS(context=create_default_context(), timeout=30, encoding='utf-8')) as ftp:
                ftp.connect(FTP_HOST)
                ftp.login()
                ftp.prot_p()
                for stem, source, rows in select:
                    record = surveys[stem] = dict(sample=source['sample'], author_collection=source['group'],
                        author_rows=len(rows), possible_protonated_structures=len(source['opportunities']),
                        paths=dict(mgf=source['mgf'], vendor_sqlite=source['raw']), bytes=source['sizes'])
                    transfers = []
                    for key, length in zip(('mgf', 'raw'), source['sizes'], strict=True):
                        if last is not None:
                            sleep(max(0., MIN_INTERVAL - (monotonic() - last)))
                        last = monotonic()
                        blob = ftp_table(ftp, source[key], length)
                        if len(blob) != length:
                            raise ValueError('FTPS length differs from the public structured index')
                        transfers.append(blob)
                    mgf, raw = transfers
                    hashes = dict(mgf=sha256(mgf).hexdigest(), vendor_sqlite=sha256(raw).hexdigest())
                    record['sha256'] = hashes
                    if stem == CE_FIRST and (hashes['mgf'], hashes['vendor_sqlite']) != (ANCHOR_MGF_SHA, ANCHOR_TDF_SHA):
                        raise ValueError('the prior CE7.1 acquisition anchor changed')
                    try:
                        peaks = parse_mgf(mgf, '+')
                        events, acquisition, instrument = vendor_rows(raw)
                        batch, names, outcomes, adducts = qualify_plate(stem, rows, structures, peaks, events, acquisition, hashes)
                    except (KeyError, ValueError, sqlite3.DatabaseError) as error:
                        record.update(status='unsupported_export_or_sqlite', error=type(error).__name__)
                        continue
                    record.update(status='audited', mgf_scan_keys=len(peaks), vendor_event_rows=len(events),
                                  vendor_instrument_metadata=instrument, outcomes=outcomes, adducts=adducts)
                    queries.extend(batch)
                    labels.extend(names)
        except (*ftplib.all_errors, ValueError) as error:
            issues['transfer_stopped'] = dict(kind=type(error).__name__, detail=str(error)[:180])
    if len({row['spectrum_id'] for row in queries}) != len(queries):
        raise ValueError('qualified source event IDs conflict')
    status = 'qualified' if queries else 'no_qualified_spectra'
    if issues:
        status = 'partial' if surveys else 'acquisition_unavailable'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status=status, accession=ACCESSION, doi=DOI, license='CC0-1.0', source_ref=STRUCTURE,
                  structure_seal_sha256=pins['structure'], structure_rows_sha256=pins['rows'],
                  index_url=INDEX_URL, index_sha256=indexed, inventory_seal_sha256=pins['inventory'],
                  source_resolution_status=resolution['status'], source_qualified_author_rows=len(structures),
                  surveys=surveys, planned_plates=[stem for stem, _, _ in select], issues=issues,
                  plan_ineligible_plates=blocked, planned_protonated_structures=promising,
                  reference_spectra=len(queries), reference_structures=len({row['molecule_id'] for row in queries}),
                  counts_by_author_collection=dict(Counter(row['plate'].split()[0] for row in labels)),
                  unique_vendor_ce_ev=dict(Counter(str(row['vendor_collision_energies'][0]) for row in labels
                                                  if len(row['vendor_collision_energies']) == 1)),
                  provenance_policy=CONFLICT_POLICY,
                  peak_ce_policy='Vendor per-precursor CE is audited separately from unverified exporter CE.',
                  bounds=dict(plates=MAX_SAMPLES, per_file_bytes=MAX_FILE_BYTES,
                              transfer_bytes=MAX_TRANSFER_BYTES, minimum_interval_s=MIN_INTERVAL),
                  queries=write_payload(out/QUERIES, queries), labels=write_payload(out/LABELS, labels),
                  competition_submission=False, evaluated_queries=0)
    write_payload(out/REPORT, report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def build(out, readback=None):
    from inspect import getsource

    from metasci_author_inventory import ACCESSION, CE_FIRST, FTP_HOST, FTP_ROOT, INDEX, INDEX_CAP, MGF_ROOT
    from metasci_author_inventory import POSITIVE, PRO2, ftp_table, get
    from metasci_precursor import DOI, parse_mgf, raw_match

    here = Path(__file__).resolve().parent
    refs = here.parents[2] / 'data' / 'references'
    structure = json.loads((refs / '075-metasci-author-structure-2026-11-30.json').read_text())
    inventory = json.loads((refs / '075-metasci-small-author-tables-2026-11-30.json').read_text())
    if (structure['ref'], inventory['ref'], inventory['status'], inventory['kaggle_status']) != (
            STRUCTURE, INVENTORY, 'VERIFIED_INVENTORY', 'COMPLETE'):
        raise ValueError('exact same-owner source references required')
    pins = dict(inventory=inventory['aggregate_sha256'], leads=inventory['result']['leads']['sha256'])
    if (structure['status'], structure['kaggle_status']) == ('VERIFIED_STRUCTURES', 'COMPLETE'):
        resolved = structure['result']
        if (resolved['status'] not in ('resolved_author_labels', 'partial') or resolved['qualified_author_rows'] <= 0
                or resolved['source_ref'] != INVENTORY or resolved['source_inventory_sha256'] != pins['inventory']
                or resolved['source_leads_sha256'] != pins['leads']):
            raise ValueError('no paper-bound structure candidates or inconsistent source lineage')
        cached = (structure['aggregate_sha256'], resolved['rows']['sha256'])
        if readback and tuple(readback) != cached:
            raise ValueError('owner-readback hashes differ from the terminal local receipt')
        readback = cached
    elif not readback or structure['status'] not in ('ADMITTED', 'WAITING_ON_KAGGLE'):
        raise ValueError('verified same-owner artifact hashes are required before building')
    if any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in readback):
        raise ValueError('invalid artifact hash')
    # Admission still verifies exact Kaggle completion, and the runtime binds immutable mounted files.
    pins.update(structure=readback[0], rows=readback[1])
    source = Path(__file__).read_text().split('\ndef build(out, readback=None):', 1)[0]
    constants = dict(ACCESSION=ACCESSION, DOI=DOI, CE_FIRST=CE_FIRST, FTP_HOST=FTP_HOST, FTP_ROOT=FTP_ROOT,
                     INDEX_URL=INDEX[0], INDEX_CAP=INDEX_CAP, MGF_ROOT=MGF_ROOT)
    code = '\n\n'.join((source, '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                        f'POSITIVE = re.compile({POSITIVE.pattern!r})\nPRO2 = re.compile({PRO2.pattern!r})',
                        *(getsource(fn) for fn in (get, ftp_table, parse_mgf, raw_match)),
                        f'run(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r})')) + '\n'
    compile(code, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    runtime, metadata = out/'run.py', out/'kernel-metadata.json'
    runtime.write_text(code)
    options = dict(id=SLUG, title=SLUG.split('/')[1], code_file='run.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[STRUCTURE, INVENTORY],
                   competition_sources=[], dataset_sources=[])
    metadata.write_text(json.dumps(options, indent=2) + '\n')
    print(json.dumps(dict(ref=SLUG + '/1', runtime_sha256=sha256(runtime.read_bytes()).hexdigest(),
                          metadata_sha256=sha256(metadata.read_bytes()).hexdigest(), output=REPORT, pins=pins), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner-readback', nargs=2, metavar=('STRUCTURE_SHA256', 'ROWS_SHA256'))
    args = parser.parse_args()
    build(args.out, args.owner_readback)
