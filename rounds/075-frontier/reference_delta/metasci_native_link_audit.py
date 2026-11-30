"""Audit MetaSci MGF scan identifiers and independent vendor timing."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import closing
import ftplib
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from ssl import create_default_context
from tempfile import TemporaryDirectory
from time import monotonic, sleep


SLUG = 'zhuating/enveda-075-metasci-native-link-audit'
QUALIFICATION = 'zhuating/enveda-075-metasci-peak-qualification/1'
QUALIFICATION_FILE = 'metasci_peak_qualification.json'
REPORT = 'metasci_native_link_audit.json'
PLATES = ('CE 7.1 - Pro 2 PASEF Pos', 'FE 5.9 - Pro 2 PASEF Pos', 'PE 14.3 - Pro 2 PASEF Pos')
MAX_BYTES = 55_000_000
INTERVAL = 2.
PPM = .5e-6
SECONDS = .25


def explicit_identifiers(fields, kind):
    if kind == 'precursor':
        keys = ('PRECURSORID', 'PRECURSOR_ID')
        token = r'\bprecursor(?:\s*id)?\s*[=:]\s*(\d+)\b'
    else:
        keys = ('FRAMEID', 'FRAME_ID')
        token = r'\bframe(?:\s*id)?\s*[=:]\s*(\d+)\b'
    return {int(fields[key]) for key in keys if fields.get(key, '').isdecimal()} | {
        int(value) for value in re.findall(token, fields.get('TITLE', ''), re.IGNORECASE)}


def mgf_headers(raw):
    records, header_keys = [], Counter()
    blocks = 0
    fields = None
    for line in raw.decode('utf-8-sig').splitlines():
        line = line.strip()
        if line == 'BEGIN IONS':
            blocks += 1
            fields, peaks = {}, 0
        elif line == 'END IONS' and fields is not None:
            header_keys.update(fields.keys())
            try:
                mz, rt = float(fields['PEPMASS'].split()[0]), float(fields['RTINSECONDS'])
            except (KeyError, ValueError, IndexError):
                pass
            else:
                if fields.get('CHARGE') == '1+' and peaks >= 4 and isfinite(mz) and isfinite(rt) and mz > 0:
                    scan = fields.get('SCANS', '')
                    scan_id = int(scan) if scan.isdecimal() else None
                    records.append((blocks, scan_id, mz, rt, explicit_identifiers(fields, 'precursor'),
                                    explicit_identifiers(fields, 'frame')))
            fields = None
        elif fields is not None and '=' in line:
            name, _, value = line.partition('=')
            if re.fullmatch(r'[A-Za-z0-9_]{1,50}', name):
                fields[name.upper()] = value.strip()
        elif fields is not None and re.match(r'^[0-9]', line):
            peaks += 1
    return records, header_keys, blocks


def vendor_frames(raw):
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'analysis.tdf'
        path.write_bytes(raw)
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('PRAGMA query_only = ON')
            fields = {row[1] for row in db.execute('PRAGMA table_info(PasefFrameMsMsInfo)')}
            ce = 'k.CollisionEnergy' if 'CollisionEnergy' in fields else 'NULL'
            instrument = dict(db.execute("SELECT Key,Value FROM GlobalMetadata WHERE Key='InstrumentName'"))
            polarity = {str(sign): count for sign, count in db.execute('SELECT Polarity,COUNT(*) FROM Frames GROUP BY Polarity')}
            rows = db.execute(f'SELECT DISTINCT p.MonoisotopicMz,p.Id,p.Parent,ms1.Time,k.Frame,ms2.Time,{ce} '
                              'FROM Precursors p JOIN Frames ms1 ON ms1.Id=p.Parent '
                              'JOIN PasefFrameMsMsInfo k ON k.Precursor=p.Id JOIN Frames ms2 ON ms2.Id=k.Frame '
                              "WHERE p.Charge=1 AND ms1.Polarity='+' AND ms2.Polarity='+' "
                              'AND p.MonoisotopicMz>0').fetchall()
    finite = [row for row in rows if all(isinstance(row[i], (int, float)) and isfinite(row[i]) for i in (0, 3, 5))]
    return sorted(finite, key=lambda row: row[0]), instrument, polarity


def uniqueness(items):
    return ('none', 'unique')[len(items)] if len(items) < 2 else 'ambiguous'


def audit_plate(mgf, raw):
    records, header_keys, blocks = mgf_headers(mgf)
    events, instrument, polarity = vendor_frames(raw)
    masses = [row[0] for row in events]
    stats, id_matches = Counter(), Counter()
    for ordinal, scan_id, mz, rt, precursors, frames in records:
        stats['scan_decimal'] += scan_id is not None
        stats['scan_equals_block_1based'] += scan_id == ordinal
        stats['scan_equals_block_0based'] += scan_id == ordinal - 1
        stats['explicit_precursor_id'] += len(precursors) == 1
        stats['explicit_fragment_frame_id'] += len(frames) == 1
        stats['conflicting_explicit_ids'] += len(precursors) > 1 or len(frames) > 1

        width = PPM * mz
        mass_rows = events[bisect_left(masses, mz - width):bisect_right(masses, mz + width)]
        parent = [row for row in mass_rows if abs(row[3] - rt) <= SECONDS]
        fragment = [row for row in mass_rows if abs(row[5] - rt) <= SECONDS]
        parent_ids = {row[1] for row in parent}
        fragment_ids = {row[1] for row in fragment}
        stats[f'parent_{uniqueness(parent_ids)}'] += 1
        stats[f'fragment_{uniqueness(fragment_ids)}'] += 1
        stats[f'union_{uniqueness(parent_ids | fragment_ids)}'] += 1
        stats['fragment_unique_parent_none'] += len(fragment_ids) == 1 and not parent_ids
        stats['parent_unique_fragment_none'] += len(parent_ids) == 1 and not fragment_ids
        stats['parent_and_fragment_unique_disagree'] += len(parent_ids) == len(fragment_ids) == 1 and parent_ids != fragment_ids

        if scan_id is not None:
            for shift in (0, 1, 97):
                scan = scan_id + shift
                id_matches[f'scans_to_precursor_shift_{shift}'] += scan in (parent_ids | fragment_ids)
                id_matches[f'scans_to_parent_frame_shift_{shift}'] += any(row[2] == scan for row in parent)
                id_matches[f'scans_to_fragment_frame_shift_{shift}'] += any(row[4] == scan for row in fragment)
        id_matches['explicit_precursor_supported'] += len(precursors) == 1 and bool(precursors & (parent_ids | fragment_ids))
        id_matches['explicit_fragment_frame_supported'] += len(frames) == 1 and any(row[4] in frames for row in fragment)
        stats['independent_fragment_unique_with_one_event_ce'] += len(fragment_ids) == 1 and len({
            row[6] for row in fragment if isinstance(row[6], (int, float)) and isfinite(row[6]) and row[6] > 0}) == 1
    return dict(mgf_blocks=blocks, header_keys=dict(header_keys), eligible_headers=len(records),
                distinct_scan_ids=len({row[1] for row in records if row[1] is not None}), vendor_ms2_events=len(events),
                vendor_unique_precursors=len({row[1] for row in events}), vendor_frame_polarity=polarity,
                instrument=instrument, counts=dict(stats), id_matches=dict(id_matches))


def run(inputs, out, pin):
    qualification = mount_json(inputs, QUALIFICATION, QUALIFICATION_FILE, pin)
    if (qualification['accession'], qualification['status'], qualification['evaluated_queries']) != (ACCESSION, 'qualified', 0):
        raise ValueError('exact upstream qualification required')
    survey = qualification['surveys']
    total = sum(sum(survey[stem]['bytes']) for stem in PLATES)
    if total > MAX_BYTES or any(survey[stem]['status'] != 'audited' for stem in PLATES):
        raise ValueError('published input plan exceeded bounds or changed')
    plates = {}
    issue = None
    try:
        with closing(ftplib.FTP_TLS(context=create_default_context(), timeout=30, encoding='utf-8')) as ftp:
            ftp.connect(FTP_HOST)
            ftp.login()
            ftp.prot_p()
            last = None
            for stem in PLATES:
                files = []
                for key, size in zip(('mgf', 'vendor_sqlite'), survey[stem]['bytes'], strict=True):
                    path = survey[stem]['paths'][key]
                    if not (path.startswith(MGF_ROOT) and path.endswith('.mgf') and key == 'mgf'
                            or path.startswith(RAW_ROOT) and path.endswith('.d/analysis.tdf') and key == 'vendor_sqlite'):
                        raise ValueError('published source file layout changed')
                    if last is not None:
                        sleep(max(0., INTERVAL - (monotonic() - last)))
                    last = monotonic()
                    raw = ftp_table(ftp, path, size)
                    if len(raw) != size or sha256(raw).hexdigest() != survey[stem]['sha256'][key]:
                        raise ValueError('published input bytes differ from the prior qualification')
                    files.append(raw)
                plates[stem] = audit_plate(*files)
    except (*ftplib.all_errors, KeyError, sqlite3.DatabaseError, ValueError) as error:
        issue = dict(kind=type(error).__name__, detail=str(error)[:180])
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='audited' if not issue and len(plates) == len(PLATES) else 'incomplete',
                  accession=ACCESSION, doi=DOI, license='CC0-1.0', source_ref=QUALIFICATION,
                  source_sha256=pin, intended_plates=list(PLATES), transfer_bytes_bound=MAX_BYTES,
                  mass_ppm=.5, retention_window_seconds=SECONDS, plates=plates, issue=issue,
                  references_exported=0, evaluated_queries=0, competition_submission=False,
                  scope='MGF headers and SQLite acquisition metadata only. Exact and shifted SCANS hypotheses are '
                        'diagnostic; no identity, peak vectors or collision energy assignments are exported.')
    (out/REPORT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def build(out):
    from inspect import getsource

    from metasci_author_inventory import ACCESSION, FTP_HOST, FTP_ROOT, MGF_ROOT, ftp_table
    from metasci_peak_qualification import RAW_ROOT, mount_json
    from metasci_precursor import DOI

    root = Path(__file__).resolve().parents[3]
    receipt = json.loads((root/'data/references/075-metasci-peak-qualification-2026-11-30.json').read_text())
    if (receipt['ref'], receipt['status'], receipt['kaggle_status'], receipt['result']['status']) != (
            QUALIFICATION, 'VERIFIED_QUALIFICATION', 'COMPLETE', 'qualified'):
        raise ValueError('exact verified qualification receipt required')
    pin = receipt['aggregate_sha256']
    if not re.fullmatch('[a-f0-9]{64}', pin):
        raise ValueError('invalid qualification receipt digest')
    source = Path(__file__).read_text().split('\ndef build(out):', 1)[0]
    constants = dict(ACCESSION=ACCESSION, DOI=DOI, FTP_HOST=FTP_HOST, FTP_ROOT=FTP_ROOT, MGF_ROOT=MGF_ROOT, RAW_ROOT=RAW_ROOT)
    code = '\n\n'.join((source, '\n'.join(f'{k} = {v!r}' for k,v in constants.items()), getsource(ftp_table),
                        getsource(mount_json), f'run(Path("/kaggle/input"), Path("/kaggle/working"), {pin!r})')) + '\n'
    compile(code, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    runtime, metadata = out/'run.py', out/'kernel-metadata.json'
    runtime.write_text(code)
    options = dict(id=SLUG, title=SLUG.split('/')[1], code_file='run.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[QUALIFICATION],
                   competition_sources=[], dataset_sources=[])
    metadata.write_text(json.dumps(options, indent=2) + '\n')
    print(json.dumps(dict(ref=SLUG+'/1', runtime_sha256=sha256(runtime.read_bytes()).hexdigest(),
                          metadata_sha256=sha256(metadata.read_bytes()).hexdigest(), output=REPORT, pin=pin)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
