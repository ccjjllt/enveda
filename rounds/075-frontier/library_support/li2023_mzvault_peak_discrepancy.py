"""Inspect the frozen Li peak-vector discrepancies without exporting a spectral library."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import li2023_mzvault_peak_probe as first
from li2023_mzvault_blind_windows import AUDITED, AUDITED_REF, ROWS, author_references
from msnlib_v8_query_coverage import digest, mounted


SLUG = 'enveda-075-li2023-mzvault-peak-discrepancy'
RESULT = 'li2023_mzvault_peak_discrepancy.json'
ANCHOR_ID = 68
PROBE_RECEIPT = '075-li2023-plant-mzvault-peak-probe-2026-11-29.json'
COVERAGE_RECEIPT = '075-li2023-plant-mzvault-coverage-2026-11-29.json'


def point_class(mass, signal):
    if not isfinite(mass):
        return 'nonfinite_mass'
    if mass == 0:
        return 'paired_zero' if signal == 0 else 'zero_mass_nonzero_signal'
    if mass < 0:
        return 'negative_mass'
    if mass < 1:
        return 'positive_mass_below_one'
    return 'mass_above_twenty_thousand' if mass > 20000 else 'mass_in_probe_window'


def row_diagnostics(masses, intensities):
    mz = unpack_vector(masses or b'', ('<', 'd', 0))
    signal = unpack_vector(intensities or b'', ('<', 'd', 0))
    if not mz or len(mz) != len(signal):
        return {}, {}, None
    pairs = tuple(zip(mz, signal, strict=True))
    categories = Counter(point_class(mass, intensity) for mass, intensity in pairs)
    original_mass = categories['mass_in_probe_window'] == len(pairs)
    original_intensity = (all(isfinite(value) and 0 <= value <= 1e30 for value in signal)
                          and max(signal) > 1e-18)
    zero_indices = [i for i, (mass, intensity) in enumerate(pairs) if mass == 0 and intensity == 0]
    filtered = tuple((mass, intensity) for mass, intensity in pairs if mass != 0 or intensity != 0)
    after_exact_zero_pairs = (bool(filtered) and original_intensity
                              and all(1 <= mass <= 20000 for mass, _ in filtered))
    increasing = after_exact_zero_pairs and all(a[0] < b[0] for a, b in zip(filtered, filtered[1:]))
    trailing = bool(zero_indices) and zero_indices == list(range(len(pairs) - len(zero_indices), len(pairs)))
    return dict(original_mass_rule=original_mass, original_intensity_rule=original_intensity,
                original_both=original_mass and original_intensity,
                contains_paired_exact_zeros=bool(zero_indices), paired_zeros_are_trailing=trailing,
                valid_after_ignoring_only_exact_zero_pairs=after_exact_zero_pairs,
                increasing_after_ignoring_only_exact_zero_pairs=increasing), dict(categories), filtered


def summarize(entries):
    items = list(entries)
    row_counts, bad_rows, bad_values = Counter(), Counter(), Counter()
    for checks, points in items:
        row_counts.update(key for key, value in checks.items() if value)
        if not checks:
            row_counts['incompatible_or_empty_vector_lengths'] += 1
        if checks.get('original_both'):
            continue
        for key, count in points.items():
            if key != 'mass_in_probe_window' and count:
                bad_rows[key] += 1
                bad_values[key] += count
    return dict(rows=len(items), row_counts=dict(row_counts), failures_by_row=dict(bad_rows),
                failures_by_decoded_value=dict(bad_values), failure_categories_can_overlap=True)


def inspect_db(path, incremental):
    observations, anchor_rows = {}, []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        names = anchor_ids(db, name_columns(db))
        if names != {ANCHOR_ID}:
            raise ValueError('The literal author figure compound lookup changed')
        name, = db.execute('SELECT Name FROM CompoundTable WHERE CompoundId=?', (ANCHOR_ID,)).fetchone()
        for sid, cid, precursor, polarity, energy, fragmentation, ion, masses, intensities, measured in db.execute('''
            SELECT SpectrumId, CompoundId, PrecursorMass, Polarity, CollisionEnergy, FragmentationMode,
                   PrecursorIonType, blobMass, blobIntensity, CASE WHEN PrecursorMass > 0 AND Polarity IN ('+', '-')
                       AND length(blobMass)>0 AND length(blobIntensity)>0 THEN 1 ELSE 0 END
            FROM SpectrumTable ORDER BY SpectrumId
        '''):
            if not measured and cid != ANCHOR_ID:
                continue
            checks, values, physical = row_diagnostics(masses, intensities)
            if measured:
                if sid in observations:
                    raise ValueError('Unexpected repeated author spectrum number')
                observations[sid] = checks, values
            if cid != ANCHOR_ID:
                continue
            row = dict(spectrum_id=sid, reported_polarity=polarity, reported_precursor=precursor,
                       reported_collision_energy=energy, collision_energy_sqlite_value_type=type(energy).__name__,
                       reported_adduct=ion, fragmentation=fragmentation, mass_blob_bytes=len(masses or b''),
                       intensity_blob_bytes=len(intensities or b''), numerics=checks, decoded_value_counts=values,
                       precursor_matches_rounded_plot=precursor is not None
                       and abs(precursor - ANCHOR['precursor']) <= ANCHOR['precursor_tolerance_da'],
                       isolated_numeric_energy_40=str(energy).strip() in ('40', '40.0', '40.00'))
            if polarity == ANCHOR['polarity'] and checks.get('valid_after_ignoring_only_exact_zero_pairs'):
                mz, signal = zip(*physical, strict=True)
                compared = anchor_match(mz, signal, sid, cid, energy, precursor)
                base = max(signal)
                row.update(figure_comparison=compared, decoded_base_peaks=[m for m, v in physical if v == base])
            anchor_rows.append(row)

    whole = summarize(observations.values())
    if whole['rows'] != EXPECTED or whole['row_counts'].get('original_both') != 1172:
        raise ValueError('The exact prefix-free little-endian Float64 result from probe /1 did not reproduce')
    if not set(incremental) <= observations.keys():
        raise ValueError('The sealed incremental spectrum IDs did not join the author archive')
    subset = summarize(observations[sid] for sid in incremental)
    positive = [row for row in anchor_rows if row.get('figure_comparison', {}).get('author_plot_compatible')]
    tied = [row['spectrum_id'] for row in positive
            if row['precursor_matches_rounded_plot'] and row['isolated_numeric_energy_40']]
    return dict(whole_db=whole, incremental_apex_absent_polarity_precursor=subset,
                figure_compound=dict(compound_id=ANCHOR_ID, name=name, all_rows=anchor_rows,
                                     figure_peak_pattern_matches=[row['spectrum_id'] for row in positive],
                                     pattern_and_precursor_and_isolated_energy_number_40=tied),
                energy_unit_corroborated=False, full_vendor_export_equality_tested=False,
                selected_layout=None)


def run(inputs, out, pins):
    author = json.loads(mounted(inputs, AUTHOR_REF, SEAL, pins['author']).read_bytes())
    path = mounted(inputs, AUTHOR_REF, DATABASE, DB_PIN)
    if (author['status'] != 'sealed' or author['database']['sha256'] != DB_PIN
            or path.stat().st_size != DB_SIZE or author['checks']['spectra']['measured_rows'] != EXPECTED):
        raise ValueError('Expected the verified original Li database')
    candidates = author_references(inputs, pins['coverage'])
    result = dict(status='audited', device='CPU', internet=False, competition_submission=False,
                  benchmark_labels_read=False, hypothesis=['<', 'd', 0], database_sha256=DB_PIN,
                  author_seal_sha256=pins['author'], coverage_ref=AUDITED_REF,
                  coverage_sha256=pins['coverage'], preceding_probe_sha256=pins['probe'],
                  figure=ANCHOR, scope='Diagnostic only. The paired-zero comparison counts numerical validity '
                                       'without changing the source vectors or asserting padding semantics. '
                                       'Rounded Figure 2c concordance cannot establish the source energy unit or export equality.',
                  **inspect_db(path, [row[0] for row in candidates]))
    out.mkdir(parents=True, exist_ok=True)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], row_counts=result['whole_db']['row_counts'],
                          incremental=result['incremental_apex_absent_polarity_precursor']['row_counts'],
                          pattern_matches=result['figure_compound']['figure_peak_pattern_matches'])), flush=True)


def build(out):
    ref = first.REFERENCES
    author = json.loads((ref / first.AUTHOR_RECEIPT).read_bytes())
    coverage = json.loads((ref / COVERAGE_RECEIPT).read_bytes())
    probe = json.loads((ref / PROBE_RECEIPT).read_bytes())
    if (any(row['status'] != 'VERIFIED' for row in (author, coverage, probe))
            or coverage['ref'] != AUDITED_REF or probe['ref'] != f'jiyujia/{first.SLUG}/1'
            or author['ref'] != first.AUTHOR_REF or probe['result']['database_sha256'] != first.DB_PIN):
        raise ValueError('Require verified author, reference inventory and peak probe receipts')
    pins = dict(author=author['seal_sha256'], coverage=coverage['result_sha256'], probe=probe['result_sha256'])
    constants = dict(**{name: getattr(first, name) for name in ('AUTHOR_REF', 'SEAL', 'DATABASE', 'DB_PIN',
                                                              'DB_SIZE', 'EXPECTED', 'ANCHOR', 'MAX_BLOB_BYTES')},
                     AUDITED_REF=AUDITED_REF, AUDITED=AUDITED, ROWS=ROWS, RESULT=RESULT, ANCHOR_ID=ANCHOR_ID)
    functions = (digest, mounted, first.unpack_vector, first.name_columns, first.anchor_ids, first.anchor_match,
                 author_references, point_class, row_diagnostics, summarize, inspect_db, run)
    runtime = '\n\n'.join(('from collections import Counter\nfrom contextlib import closing\n'
                             'from hashlib import file_digest,sha256\nimport json,re,sqlite3,struct\n'
                             'from math import isfinite\nfrom pathlib import Path',
                             '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                             *(getsource(f) for f in functions),
                             f'run(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r})\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[], kernel_sources=[first.AUTHOR_REF, AUDITED_REF], docker_image=first.author.IMAGE)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'run.py').write_text(runtime)
        (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', mounts=metadata['kernel_sources'], pins=pins, output=RESULT,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path)
    print(json.dumps(build(cli.parse_args().out)))
