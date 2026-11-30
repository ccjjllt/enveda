"""Stream published FRIGID peaks for a frozen, training-matched catalog selection."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import frigid_synthetic_extract as native


HERE = Path(__file__).resolve().parent
OWNER = native.inventory.OWNER
SLUG = 'enveda-075-frigid-matched-native-peaks'
SELECT_REF = f'{OWNER}/enveda-075-frigid-matched-catalog/1'
SELECT_SEAL = 'frigid_matched_catalog_seal.json'
SELECT_CATALOG = 'frigid_matched_catalog.parquet'
MINIMUM = 4096
ADDUCT = '[M+H]+'


def from_selection(inputs, pins):
    import pyarrow.parquet as pq

    report_file = checked(mounted(inputs, SELECT_REF, SELECT_SEAL), pins['selection_seal_sha256'])
    report = json.loads(report_file.read_bytes())
    inventory = json.loads(checked(mounted(inputs, INVENTORY_REF, INVENTORY_REPORT),
                                   pins['inventory_report_sha256']).read_bytes())
    identity = ('inventory_ref', 'inventory_report_sha256', 'inventory_catalog_sha256', 'selection_sha256',
                'measured_ref', 'measured_seal_sha256', 'selected_rows', 'selected_structures', 'matched_support')
    if (report['status'] != 'sealed' or report['adduct'] != ADDUCT or report['no_gold_export'] is not True
            or any(report.get(key) != pins[key] for key in identity)
            or report['inventory_catalog_sha256'] != inventory['sample_sha256']
            or report['holdouts'] != inventory['holdouts'] or not MINIMUM <= report['matched_support'] <= report['selected_structures']):
        raise ValueError('The exact training-matched FRIGID selection is unusable')
    path = checked(mounted(inputs, SELECT_REF, SELECT_CATALOG), report['selection_sha256'])
    rows = pq.read_table(path).to_pylist()
    wanted = {row['spectrum_id']: row for row in rows}
    groups, counts = {}, Counter()
    for row in rows:
        index, key = row['selection_index'], row['official_key']
        if (not row['spectrum_id'] or row['published_ion'] != ADDUCT or not row['precursor_formula']
                or groups.setdefault(index, key) != key):
            raise ValueError('One matched FRIGID acquisition differs from the selected roster')
        counts[key] += 1
    n = report['selected_structures']
    if (len(wanted) != len(rows) or len(rows) != report['selected_rows'] or set(groups) != set(range(n))
            or len(counts) != n or any(not 1 <= count <= 3 for count in counts.values())):
        raise ValueError('Matched FRIGID catalog cardinality or scan count changed')
    return wanted


def extract(inputs, out, pins):
    import pyarrow as pa
    import pyarrow.parquet as pq

    wanted = from_selection(inputs, pins)
    observed, invalid = {}, set()
    start = monotonic()
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'CASMI-matched-synthetic-extract/1'}
    with urlopen(Request(ORIGINAL_ARCHIVE, headers=headers), timeout=150) as response:
        stream = ArchiveStream(response)
        with tarfile.open(fileobj=stream, mode='r|gz', bufsize=4 << 20) as archive:
            scanned = 0
            while (member := archive.next()) is not None:
                archive.members.clear()
                scanned += 1
                if scanned % 250_000 == 0:
                    print(json.dumps(dict(members=scanned, bytes=stream.size, recovered=len(observed))), flush=True)
                name = PurePosixPath(member.name)
                if not member.isfile() or name.suffix != '.json':
                    continue
                stem = name.stem
                row = wanted.get(stem) or wanted.get(stem.removeprefix('pred_'))
                if row is None:
                    continue
                alias = row['spectrum_id']
                if alias in observed or alias in invalid or not 0 < member.size < 1 << 20:
                    raise ValueError('Duplicated or oversized selected FRIGID peak payload')
                with archive.extractfile(member) as data:
                    entry = json.load(data)
                if (entry.get('spec_name') not in (None, alias, stem) or entry.get('cand_ion') != ADDUCT
                        or entry.get('cand_form') != row['precursor_formula']):
                    raise ValueError('FRIGID peak archive disagrees with its selected published label')
                peaks = read_peaks(entry.get('output_tbl'), pins['explicit_mz_field'])
                if peaks is None:
                    invalid.add(alias)
                    continue
                mz, intensity = (list(values) for values in zip(*peaks, strict=True))
                observed[alias] = dict(row, spectrum_adduct=ADDUCT, native_mz_field=pins['explicit_mz_field'],
                                       mz=mz, intensity=intensity)
        while stream.read(4 << 20):
            pass
    if stream.hash.hexdigest() != ARCHIVE_MD5 or not observed:
        raise ValueError('No verified recovered native spectra, or published compressed MD5 changed')
    records = [observed[alias] for alias in wanted if alias in observed]
    path = out / SPECTRA
    pq.write_table(pa.Table.from_pylist(records), path, compression='zstd')
    seal = dict(pins, status='sealed', selection_ref=SELECT_REF, adduct=ADDUCT, published_archive=ORIGINAL_ARCHIVE,
                archive_md5=ARCHIVE_MD5, archive_bytes=stream.size, archive_members=scanned,
                recovered_rows=len(records), recovered_structures=len({row['official_key'] for row in records}),
                invalid_peak_rows=len(invalid), missing_rows=len(wanted) - len(records) - len(invalid),
                spectra_sha256=digest(path), wall_seconds=monotonic() - start, competition_submission=False)
    (out / REPORT).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def build(out, selection_seal, inventory_receipt):
    inv = json.loads(inventory_receipt.read_bytes())
    selected_bytes = selection_seal.read_bytes()
    selected = json.loads(selected_bytes)
    if (inv['status'] != 'VERIFIED' or inv['ref'] != native.INVENTORY_REF
            or inv['extraction_state'] != 'EXPLICIT_MZ_WITNESSED' or selected['status'] != 'sealed'
            or selected['inventory_ref'] != native.INVENTORY_REF or selected['inventory_report_sha256'] != inv['result_sha256']
            or selected['inventory_catalog_sha256'] != inv['result']['sample_sha256']
            or selected['holdouts'] != inv['result']['holdouts'] or selected['adduct'] != ADDUCT
            or selected['no_gold_export'] is not True or not MINIMUM <= selected['matched_support'] <= selected['selected_structures']
            or not re.fullmatch('[a-f0-9]{64}', selected['selection_sha256'])):
        raise ValueError('Expected a verified public inventory and a sufficient frozen matched training selection')
    mz_field = next(field for field in native.RAW_FIELDS if field in inv['extraction_observed_peak_fields'])
    names = ('inventory_ref', 'inventory_report_sha256', 'inventory_catalog_sha256', 'selection_sha256',
             'measured_ref', 'measured_seal_sha256', 'selected_rows', 'selected_structures', 'matched_support')
    pins = dict({key: selected[key] for key in names}, selection_seal_sha256=sha256(selected_bytes).hexdigest(),
                explicit_mz_field=mz_field)
    constants = {key: globals()[key] for key in ('SELECT_REF', 'SELECT_SEAL', 'SELECT_CATALOG', 'MINIMUM', 'ADDUCT')}
    constants.update({key: getattr(native, key) for key in ('ORIGINAL_ARCHIVE', 'ARCHIVE_MD5', 'UPPER_ARCHIVE_BYTES',
                                                          'INVENTORY_REF', 'INVENTORY_REPORT', 'REPORT', 'SPECTRA')})
    prelude = ('from collections import Counter\nfrom hashlib import file_digest,md5\nimport json,tarfile\n'
               'from math import isfinite\nfrom pathlib import Path,PurePosixPath\nfrom time import monotonic\n'
               'from urllib.request import Request,urlopen')
    code = '\n\n'.join((prelude, '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                        *(getsource(fn) for fn in (native.checked, native.digest, native.mounted, native.ArchiveStream,
                                                   native.read_peaks, from_selection, extract)),
                        f'extract(Path("/kaggle/input"),Path("/kaggle/working"),{pins!r})')) + '\n'
    compile(code, SLUG, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[SELECT_REF, native.INVENTORY_REF],
                competition_sources=[], dataset_sources=[], docker_image=image)
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{SLUG}/1', pins=pins, outputs=[native.REPORT, native.SPECTRA],
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('out', 'selection_seal', 'inventory_receipt'):
        parser.add_argument('--' + option.replace('_', '-'), type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
