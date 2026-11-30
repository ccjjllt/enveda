"""Probe the sealed Li SQLite peak vectors on offline Kaggle CPU."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
import struct

import li2023_mzvault_acquire as author
from msnlib_v8_query_coverage import digest, mounted


SLUG = 'enveda-075-li2023-mzvault-peak-probe'
AUTHOR_REF = f'jiyujia/{author.SLUG}/1'
DATABASE, SEAL, DB_SIZE, DB_PIN = author.DATABASE, author.RECEIPT, author.SIZE, author.SHA256
REFERENCES = Path(__file__).resolve().parents[3] / 'data/references'
AUTHOR_RECEIPT = '075-li2023-plant-mzvault-assets-2026-11-29.json'
RESULT = 'li2023_mzvault_peak_probe.json'
EXPECTED = 1896
MAX_BLOB_BYTES = 1 << 20
LAYOUTS = tuple((order, code, prefix) for order in ('<', '>') for code in ('f', 'd') for prefix in (0, 4, 8))
ANCHOR = dict(paper=author.PAPER, figure='2c', name='jatrorrhizine', polarity='+', raw_energy_label=40.,
              precursor=338.1400, precursor_tolerance_da=.03,
              plotted_centroids=[279.1, 294.1, 308.1, 322.1, 323.1, 338.1], plotted_base_peak=322.1,
              plotted_tolerance_da=.055)
EXPORT_DOC = 'https://ccms-ucsd.github.io/GNPSDocumentation/batchuploadmzvault/'
MASSIVE = 'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=1f604f5b91654c10b8d8d5a7841df782'


def unpack_vector(blob, layout):
    order, code, prefix = layout
    width = struct.calcsize(order + code)
    size = len(blob) - prefix
    if not 0 < size <= MAX_BLOB_BYTES or size % width:
        return ()
    if prefix and int.from_bytes(blob[:prefix], 'little' if order == '<' else 'big') != size // width:
        return ()
    return tuple(value for (value,) in struct.iter_unpack(order + code, memoryview(blob)[prefix:]))


def name_columns(db):
    allowed = {'compoundname', 'name', 'compounddescription', 'description', 'displayname', 'molecule', 'compound'}
    return [name for _, name, *_ in db.execute('PRAGMA table_info(CompoundTable)') if name.lower() in allowed]


def anchor_ids(db, fields):
    if not fields:
        return set()
    cols = ','.join('"' + field.replace('"', '""') + '"' for field in fields)
    match = re.compile(r'\bjatrorrhizine\b', re.IGNORECASE)
    return {cid for cid, *names in db.execute(f'SELECT CompoundId,{cols} FROM CompoundTable')
            if any(isinstance(name, str) and match.search(name) for name in names)}


def anchor_match(masses, intensities, sid, cid, raw_energy, precursor):
    offsets = [min(abs(reference - measured) for measured in masses) for reference in ANCHOR['plotted_centroids']]
    max_intensity = max(intensities)
    base_peaks = [mass for mass, intensity in zip(masses, intensities, strict=True) if intensity == max_intensity]
    base_error = min(abs(mass - ANCHOR['plotted_base_peak']) for mass in base_peaks)
    compatible = all(error <= ANCHOR['plotted_tolerance_da'] for error in [*offsets, base_error])
    return dict(spectrum_id=sid, compound_id=cid, raw_energy=raw_energy, precursor=precursor,
                peak_count=len(masses), plotted_peak_abs_errors_da=offsets, plotted_base_peak_abs_error_da=base_error,
                base_peak_count=len(base_peaks), author_plot_compatible=compatible)


def inspect_peaks(path):
    studies = {layout: dict(layout=layout, mass_rows=0, intensity_rows=0, compatible_rows=0, increasing_mass_rows=0,
                            anchor_checks=[]) for layout in LAYOUTS}
    counters = Counter()
    measured = 0
    anchor_rows = []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        fields = name_columns(db)
        literal_ids = anchor_ids(db, fields)
        for sid, cid, precursor, mode, energy, masses, intensities in db.execute('''
            SELECT SpectrumId, CompoundId, PrecursorMass, Polarity, CollisionEnergy, blobMass, blobIntensity
            FROM SpectrumTable
            WHERE PrecursorMass > 0 AND Polarity IN ('+', '-') AND length(blobMass) > 0 AND length(blobIntensity) > 0
            ORDER BY SpectrumId
        '''):
            measured += 1
            counters[len(masses) % 8, len(intensities) % 8] += 1
            raw_energy = str(energy).strip()
            check_figure = (cid in literal_ids and mode == ANCHOR['polarity']
                            and abs(precursor - ANCHOR['precursor']) <= ANCHOR['precursor_tolerance_da']
                            and raw_energy in ('40', '40.0', '40.00'))
            if check_figure:
                anchor_rows.append(sid)
            for layout, report in studies.items():
                mz = unpack_vector(masses, layout)
                signal = unpack_vector(intensities, layout)
                mass_ok = bool(mz and all(isfinite(value) and 1 <= value <= 20000 for value in mz))
                signal_ok = bool(signal and all(isfinite(value) and 0 <= value <= 1e30 for value in signal)
                                 and max(signal) > 1e-18)
                report['mass_rows'] += int(mass_ok)
                report['intensity_rows'] += int(signal_ok)
                if mass_ok and signal_ok and len(mz) == len(signal):
                    report['compatible_rows'] += 1
                    report['increasing_mass_rows'] += int(all(a < b for a, b in zip(mz, mz[1:])))
                    if check_figure:
                        report['anchor_checks'].append(anchor_match(mz, signal, sid, cid, raw_energy, precursor))
    if measured != EXPECTED:
        raise ValueError('The sealed measurement row census changed')
    full = [report for report in studies.values() if report['compatible_rows'] == measured]
    anchor_proof = [report for report in full if any(row['author_plot_compatible'] for row in report['anchor_checks'])]
    identified = len(full) == len(anchor_proof) == 1
    evidence = ('author_example_mass_and_base_peak_compatible' if identified else
                'unique_numeric_layout_author_anchor_unconfirmed' if len(full) == 1 else 'layout_unresolved')
    return dict(measured_rows=measured, candidate_layouts=list(studies.values()), full_compatible_layouts=len(full),
                author_example_compatible_layouts=len(anchor_proof), compound_name_fields=fields,
                literal_anchor_compounds=sorted(literal_ids), candidate_anchor_rows=anchor_rows,
                length_mod8_counts={f'{a},{b}': n for (a, b), n in sorted(counters.items())},
                evidence_status=evidence, selected_layout=anchor_proof[0]['layout'] if identified else None)


def run(inputs, out, author_pin):
    seal = json.loads(mounted(inputs, AUTHOR_REF, SEAL, author_pin).read_bytes())
    path = mounted(inputs, AUTHOR_REF, DATABASE, DB_PIN)
    if (seal['status'] != 'sealed' or seal['role'] != 'author_asset_acquisition'
            or seal['competition_submission'] is not False or seal['benchmark_labels_read'] is not False
            or seal['database']['sha256'] != DB_PIN or seal['database']['bytes'] != DB_SIZE
            or path.stat().st_size != DB_SIZE or seal['checks']['spectra']['measured_rows'] != EXPECTED):
        raise ValueError('The sealed author reference changed')
    report = dict(status='audited', author_ref=AUTHOR_REF, author_seal_sha256=author_pin,
                  database_sha256=DB_PIN, device='CPU', internet=False, competition_submission=False,
                  benchmark_labels_read=False, published_anchor=ANCHOR, vendor_export=EXPORT_DOC,
                  author_massive_deposition=MASSIVE, full_vendor_export_equality_tested=False,
                  conclusions_scope='Numeric layout compatibility and rounded author-plot evidence only. '
                                    'Intensity units and normalization, adduct, and exact full export agreement are unverified.',
                  **inspect_peaks(path))
    out.mkdir(parents=True, exist_ok=True)
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'evidence_status', 'selected_layout', 'measured_rows')}))


def build(out):
    receipt = json.loads((REFERENCES / AUTHOR_RECEIPT).read_bytes())
    pin = receipt['seal_sha256']
    if (receipt['status'] != 'VERIFIED' or receipt['ref'] != AUTHOR_REF
            or receipt['seal']['database']['sha256'] != DB_PIN or not re.fullmatch('[a-f0-9]{64}', pin)):
        raise ValueError('Need the verified original author acquisition')
    constants = ('AUTHOR_REF', 'DATABASE', 'SEAL', 'DB_SIZE', 'DB_PIN', 'RESULT', 'EXPECTED', 'MAX_BLOB_BYTES',
                 'LAYOUTS', 'ANCHOR', 'EXPORT_DOC', 'MASSIVE')
    runtime = '\n\n'.join((
        'from collections import Counter\nfrom contextlib import closing\nfrom hashlib import file_digest\n'
        'import json,re,sqlite3,struct\nfrom math import isfinite\nfrom pathlib import Path',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        *(getsource(fn) for fn in (digest, mounted, unpack_vector, name_columns, anchor_ids, anchor_match,
                                   inspect_peaks, run)),
        f'run(Path("/kaggle/input"), Path("/kaggle/working"), {pin!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[], kernel_sources=[AUTHOR_REF], docker_image=author.IMAGE)
    meta_text = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(meta_text)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], outputs=[RESULT], author_seal_sha256=pin,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(meta_text.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
