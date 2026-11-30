"""Stream the official simulation archive into a fixed scaffold-separated training prefix."""

import argparse
from collections import Counter
from hashlib import md5, sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from runpy import run_path
import tarfile
from time import monotonic
from urllib.request import Request, urlopen

from native_head_training_roster import checked, digest, mounted
import frigid_synthetic_inventory as inventory


SLUG = 'enveda-075-frigid-synthetic-raw-peaks'
ORIGINAL_ARCHIVE = inventory.ARCHIVE_URL
ARCHIVE_MD5 = inventory.ARCHIVE_MD5
UPPER_ARCHIVE_BYTES = 7_100_000_000
INVENTORY_REF = f'{inventory.OWNER}/{inventory.SLUG}/1'
INVENTORY_REPORT = inventory.REPORT
CATALOG = inventory.SAMPLE
PARENTS = 8192
RAW_FIELDS = ('ms2_mz', 'ms2_mzs', 'mz', 'mzs', 'exact_mz')
REPORT, SPECTRA = 'frigid_synthetic_peaks_seal.json', 'frigid_synthetic_peaks.parquet'


class ArchiveStream:
    def __init__(self, response):
        self.response = response
        self.size = 0
        self.hash = md5()

    def read(self, count):
        block = self.response.read(count)
        self.size += len(block)
        if self.size > UPPER_ARCHIVE_BYTES:
            raise ValueError('Archive stream exceeded the published compressed-size envelope')
        self.hash.update(block)
        return block


def read_peaks(table, mz_field):
    if not isinstance(table, dict):
        return None
    mz, intensity = table.get(mz_field), table.get('ms2_inten')
    if not isinstance(mz, list) or not isinstance(intensity, list) or len(mz) != len(intensity):
        return None
    try:
        peaks = [(float(m), float(i)) for m, i in zip(mz, intensity, strict=True)]
    except (ValueError, TypeError):
        return None
    peaks = [(m, i) for m, i in peaks if isfinite(m) and isfinite(i) and m > 0. and i > 0.]
    return sorted(peaks) if len(peaks) >= 4 else None


def extract(inputs, out, inventory_pin, sample_pin, expected_indexes, mz_field):
    import pyarrow as pa
    import pyarrow.parquet as pq

    inventory_report = checked(mounted(inputs, INVENTORY_REF, INVENTORY_REPORT), inventory_pin)
    inventory_metadata = json.loads(inventory_report.read_bytes())
    if (inventory_metadata['sample_sha256'] != sample_pin
            or inventory_metadata['selected_structures'] != expected_indexes
            or inventory_metadata['first_training_prefix'] != PARENTS
            or inventory_metadata['no_gold_export'] is not True):
        raise ValueError('The mounted inventory does not bind the intended catalog and training prefix')
    path = checked(mounted(inputs, INVENTORY_REF, CATALOG), sample_pin)
    rows = pq.read_table(path, filters=[('selection_index', '<', PARENTS)]).to_pylist()
    wanted = {r['spectrum_id']: r for r in rows}
    if (len(wanted) != len(rows) or not PARENTS <= len(wanted) <= 3 * PARENTS
            or len({r['official_key'] for r in rows}) != PARENTS
            or sorted({r['selection_index'] for r in rows}) != list(range(PARENTS))):
        raise ValueError('The ordered 8,192-structure prefix differs from the sealed inventory')
    observed, unusable, start = {}, Counter(), monotonic()
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'CASMI-synthetic-extract/1'}
    with urlopen(Request(ORIGINAL_ARCHIVE, headers=headers), timeout=150) as response:
        stream = ArchiveStream(response)
        with tarfile.open(fileobj=stream, mode='r|gz', bufsize=4 << 20) as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not member.isfile() or name.suffix != '.json':
                    continue
                stem = name.stem
                sample = wanted.get(stem) or wanted.get(stem.removeprefix('pred_'))
                if sample is None:
                    continue
                alias = sample['spectrum_id']
                if alias in observed or alias in unusable:
                    raise ValueError('Multiple original archive JSON files bind the same selected spectrum ID')
                if not 0 < member.size < (1 << 20):
                    raise ValueError('Unexpected peak-payload size')
                with archive.extractfile(member) as data:
                    record = json.load(data)
                if record.get('spec_name') not in (None, alias, stem):
                    raise ValueError('Peak payload and published label have different spectrum IDs')
                if record.get('cand_form') != sample['precursor_formula']:
                    raise ValueError('Published parent formula and original spectrum formula disagree')
                ion = record.get('cand_ion')
                declared = sample['published_ion']
                if declared and ion and declared != ion:
                    raise ValueError('Published parent ion and original spectrum ion disagree')
                payload = read_peaks(record.get('output_tbl'), mz_field)
                if payload is None or ion != '[M+H]+':
                    unusable[alias] = ('unsupported_ion' if ion != '[M+H]+' else 'no_explicit_valid_peaks')
                    continue
                mz, intensity = (list(v) for v in zip(*payload, strict=True))
                observed[alias] = dict(sample, spectrum_adduct=ion, native_mz_field=mz_field,
                                       mz=mz, intensity=intensity)
        while stream.read(4 << 20):
            pass
        actual_md5 = stream.hash.hexdigest()
        actual_bytes = stream.size
    if actual_md5 != ARCHIVE_MD5:
        raise ValueError('The complete stream differs from the published archive MD5')
    if not observed:
        raise ValueError('No published native peak payload survived the fixed selection and supported-adduct filter')
    ordered = [observed[key] for key in wanted if key in observed]
    path = out / SPECTRA
    pq.write_table(pa.Table.from_pylist(ordered), path, compression='zstd')
    seal = dict(status='sealed', published_archive=ORIGINAL_ARCHIVE, archive_md5=actual_md5,
                archive_bytes=actual_bytes, sample_sha256=sample_pin, inventory_ref=INVENTORY_REF,
                inventory_report_sha256=inventory_pin,
                inventory_selected_structures=expected_indexes, fixed_parent_prefix=PARENTS, selected_rows=len(wanted),
                recovered_rows=len(observed), recovered_structures=len({r['official_key'] for r in ordered}),
                missing_rows=len(wanted) - len(observed) - len(unusable), dropped_reasons=dict(Counter(unusable.values())),
                explicit_mz_field=mz_field, adduct='[M+H]+', source_peak_units='native declared synthetic m/z',
                spectra_sha256=digest(path), wall_seconds=monotonic() - start, competition_submission=False)
    (out / REPORT).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def build(out, receipt):
    document = json.loads(receipt.read_bytes())
    result = document.get('result', {})
    observed = document.get('extraction_observed_peak_fields', [])
    if (document.get('ref') != INVENTORY_REF or document.get('status') != 'VERIFIED'
            or document.get('kernel_status') != 'COMPLETE'
            or document.get('extraction_state') != 'EXPLICIT_MZ_WITNESSED'
            or not observed or not set(observed) <= set(RAW_FIELDS)
            or any(not re.fullmatch('[0-9a-f]{64}', pin or '')
                   for pin in (document.get('result_sha256'), result.get('sample_sha256')))
            or result.get('no_gold_export') is not True
            or result.get('first_training_prefix') != PARENTS):
        raise ValueError('This build requires the exact verified inventory with a native m/z witness')
    mz_field = next(field for field in RAW_FIELDS if field in observed)
    common = run_path(str(Path(__file__).resolve().parent.parent / 'virtual_np/build.py'))
    values = ('ORIGINAL_ARCHIVE', 'ARCHIVE_MD5', 'UPPER_ARCHIVE_BYTES', 'INVENTORY_REF', 'INVENTORY_REPORT', 'CATALOG',
              'PARENTS', 'REPORT', 'SPECTRA')
    imports = ('from collections import Counter\nfrom hashlib import file_digest,md5,sha256\n'
               'import json\nfrom math import isfinite\nfrom pathlib import Path,PurePosixPath\n'
               'import tarfile\nfrom time import monotonic\nfrom urllib.request import Request,urlopen')
    source = '\n\n'.join((imports, '\n'.join(f'{k} = {globals()[k]!r}' for k in values),
                          *(getsource(fn) for fn in (checked, digest, mounted, ArchiveStream, read_peaks, extract)),
                          f"extract(Path('/kaggle/input'),Path('/kaggle/working'),{document['result_sha256']!r},"
                          f"{result['sample_sha256']!r},"
                          f"{result['selected_structures']!r},{mz_field!r})\n"))
    compile(source, SLUG, 'exec')
    owner = inventory.OWNER
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[INVENTORY_REF],
                    dataset_sources=[], competition_sources=[], docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), outputs=[REPORT, SPECTRA])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
