"""Acquire the author MSnLib v8 catalogue or its native-MS2 metadata on Kaggle."""

import argparse
from collections import Counter
from hashlib import file_digest, md5, sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OWNER = 'jiyujia'
RECORD = '21105617'
ORIGIN = f'https://zenodo.org/api/records/{RECORD}/files'
CATALOGUE = '20250828_9libraries_only_detected_cleaned.parquet'
CATALOGUE_PIN = (57_597_860, 'fe0fd40f75eebe8a09247a370da81c86')
CATALOGUE_INDEX = 'msnlib_v8_detected_catalogue_index.parquet'
NATIVE_INDEX = 'msnlib_v8_native_ms2_metadata.parquet'
SEAL = 'msnlib_v8_catalogue_seal.json'
MODE = 'catalogue'
MS2_PINS = {
    '20241003_enamdisc_neg_ms2.mgf': (86_101_398, 'bcb99ea1f55e75598379cdd854c7e850'),
    '20241003_enamdisc_pos_ms2.mgf': (173_166_537, 'e052a8e08518ebb225c023b215b4201e'),
    '20241003_enammol_neg_ms2.mgf': (21_669_287, '9517d2bfe2c9136b1c70e079cbd873aa'),
    '20241003_enammol_pos_ms2.mgf': (59_326_043, '4cc62abd8c88b7af8990fbc9fedbf9c8'),
    '20241003_mcebio_neg_ms2.mgf': (63_144_779, '4dbe6b239aa8fbf9ddc1157fd5c5dc5e'),
    '20241003_mcebio_pos_ms2.mgf': (115_821_305, 'b58a948ce447292e8525c683081f12db'),
    '20241003_mcedrug_neg_ms2.mgf': (21_275_005, '566d74b8c6a86d6576c22fd889cf6b07'),
    '20241003_mcedrug_pos_ms2.mgf': (39_523_164, '960cdfd3a9f364c1157103c8026459af'),
    '20241003_mcescaf_neg_ms2.mgf': (30_979_466, 'c5821147ba09ef68f904c62a1c0cdb19'),
    '20241003_mcescaf_pos_ms2.mgf': (73_916_484, 'f377baee86a1b8e29829bf3f0f37423c'),
    '20241003_nihnp_neg_ms2.mgf': (35_326_037, 'c71a7a140b1246397b59805bdf6242be'),
    '20241003_nihnp_pos_ms2.mgf': (45_098_484, '1cb5fd745af621178734bed257c41be0'),
    '20241003_otavapep_neg_ms2.mgf': (12_569_818, '818dab9276219a863b60e44cc7d5c1e9'),
    '20241003_otavapep_pos_ms2.mgf': (18_659_234, '48e4fb00e3c4ccf3342a608c2907c960'),
    '20250828_mcediv_50k_sub_neg_ms2.mgf': (109_745_944, '1174b181481bbea0b4b833adb9dbca58'),
    '20250828_mcediv_50k_sub_pos_ms2.mgf': (245_268_954, '04bec4e884cbfe6f1c9265700b1d84ca'),
    '20250828_targetmol_hts_np_neg_ms2.mgf': (16_552_003, '1ec1b270f154da5e94bd66d91e8b1799'),
    '20250828_targetmol_hts_np_pos_ms2.mgf': (17_756_464, '15ef1e68450e1ffb1f96fb4a2f58ad49'),
}
CATALOGUE_FIELDS = {
    'raw_smiles': ('smiles', 'moleculesmiles', 'compoundsmiles', 'structurecanonicalsmiles', 'canonicalsmiles', 'isomericsmiles'),
    'raw_inchikey': ('inchikey', 'moleculeinchikey', 'compoundinchikey', 'inchikey2d', 'inchikey14'),
    'raw_inchi': ('inchi', 'moleculeinchi', 'compoundinchi'),
    'catalogue_library': ('library', 'libraryname', 'compoundlibrary', 'source', 'sourcefile', 'sourcefilename', 'samplename'),
    'catalogue_adduct': ('adduct', 'adducttype', 'iontype', 'ionadduct'),
    'catalogue_polarity': ('polarity', 'ionmode', 'ionizationmode', 'ionisationmode'),
}


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def download(path, expected):
    url = f'{ORIGIN}/{path.name}/content'
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'Enveda-MS2-public-catalogue-audit'})
            old, strong, size = md5(usedforsecurity=False), sha256(), 0
            with urlopen(request, timeout=120) as response, path.open('wb') as stream:
                while chunk := response.read(1 << 20):
                    size += len(chunk)
                    if size > expected[0]:
                        raise ValueError(f'Source file exceeds its fixed size: {path.name}')
                    old.update(chunk)
                    strong.update(chunk)
                    stream.write(chunk)
            if (size, old.hexdigest()) != expected:
                raise ValueError(f'Source size or Zenodo checksum changed: {path.name}')
            return dict(url=url, bytes=size, md5=expected[1], sha256=strong.hexdigest())
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            retry = exc.headers.get('Retry-After', '') if isinstance(exc, HTTPError) else ''
            sleep(max(int(retry), 3) if retry.isdigit() else 5 * (attempt + 1))
    raise RuntimeError(f'Failed to read {path.name}')


def catalogue_report(path, out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    def is_text(typ):
        value = typ.value_type if pa.types.is_dictionary(typ) else typ
        return pa.types.is_string(value) or pa.types.is_large_string(value)

    available = {re.sub(r'[^a-z0-9]', '', field.name.lower()): field.name for field in schema if is_text(field.type)}
    found = {target: next((available[name] for name in aliases if name in available), None)
             for target, aliases in CATALOGUE_FIELDS.items()}
    selected = {key: name for key, name in found.items() if name is not None}
    report = dict(rows=file.metadata.num_rows, row_groups=file.metadata.num_row_groups,
                  columns=[dict(name=field.name, type=str(field.type)) for field in schema], field_map=found,
                  scope='Author detected-compound catalogue. No native MS2, scan provenance, spectral match, or benchmark hit is inferred.')
    if not any(name in selected for name in ('raw_smiles', 'raw_inchikey', 'raw_inchi')):
        report['projection'] = 'no mapped identity fields, see raw catalogue and schema'
        return report
    table = file.read(columns=list(selected.values())).rename_columns(list(selected))
    filename = out / CATALOGUE_INDEX
    pq.write_table(table, filename, compression='zstd')
    report['projected_rows'] = table.num_rows
    report['projection_sha256'] = digest(filename)
    report['nonnull_rows'] = {name: table.num_rows - table[name].null_count for name in table.column_names}
    for axis in ('catalogue_library', 'catalogue_polarity', 'catalogue_adduct'):
        if axis in selected:
            counts = Counter(table[axis].to_pylist())
            report[axis + '_values'] = len(counts)
            report[axis + '_counts'] = {str(value): count for value, count in counts.most_common(40)}
    return report


def native_rows(path, library, polarity):
    fields, count = None, 0
    with path.open(encoding='utf-8-sig') as stream:
        for raw in stream:
            line = raw.strip()
            if line == 'BEGIN IONS':
                if fields is not None:
                    raise ValueError(f'Nested spectrum in {path.name}')
                fields, count = {}, 0
            elif line == 'END IONS':
                if fields is None:
                    raise ValueError(f'Spectrum closes without opening in {path.name}')
                yield native_record(fields, count, path.name, library, polarity)
                fields = None
            elif line and fields is not None:
                if '=' in line:
                    key, value = line.split('=', 1)
                    fields[key.upper().strip()] = value.strip()
                elif float_pair(line):
                    count += 1
    if fields is not None:
        raise ValueError(f'Unclosed spectrum in {path.name}')


def float_pair(line):
    try:
        mass, intensity = map(float, line.split()[:2])
        return isfinite(mass) and isfinite(intensity) and mass > 0 and intensity > 0
    except ValueError:
        return False


def native_record(fields, count, name, library, polarity):
    spectype = fields.get('SPECTYPE', '').upper().replace(' ', '_')
    if fields.get('MSLEVEL') != '2' or spectype not in ('', 'SINGLE_BEST_SCAN', 'SINGLE_SCAN'):
        return 'not_native_single_ms2', None
    if count < 4:
        return 'fewer_than_four_positive_peaks', None
    smiles = fields.get('SMILES', '')
    inchikey = fields.get('INCHIAUX', '').upper()
    if not smiles or not re.fullmatch(r'[A-Z]{14}-[A-Z]{10}-[A-Z]', inchikey):
        return 'missing_structure', None
    adduct = fields.get('ADDUCT', '').replace(' ', '')
    sign = '+' if polarity == 'positive' else '-'
    if not adduct.endswith(sign) or fields.get('IONMODE', '').lower() != polarity:
        return 'unknown_or_conflicting_ion', None
    usi = fields.get('USI', '').strip('[] ')
    feature = fields.get('FEATURE_ID', '')
    scan = fields.get('SCANS', '')
    raw_file = re.search(r'([^/\\]+\.(?:mzML|raw))(?=\s|$)', feature, flags=re.I)
    if not re.fullmatch(r'\d+', scan) or (not raw_file and not usi.startswith('mzspec:')) or ',' in usi:
        return 'missing_single_scan_provenance', None
    try:
        precursor = float(fields.get('PEPMASS', '').split()[0])
        neutral_mass = float(fields.get('EXACTMASS', ''))
    except (ValueError, IndexError):
        return 'missing_mass', None
    if not all(isfinite(value) and value > 0 for value in (precursor, neutral_mass)):
        return 'invalid_mass', None
    record = dict(source_file=name, library=library, polarity=polarity, adduct=adduct,
                  smiles=smiles, inchikey=inchikey, formula=fields.get('FORMULA'), precursor_mz=precursor,
                  exact_mass=neutral_mass, usi=usi, raw_file=raw_file[1] if raw_file else None,
                  scan=int(scan), feature_id=feature, dataset=fields.get('DATASET_ID'), peaks=count,
                  collision_energy=fields.get('COLLISION_ENERGY'), precursor_purity=fields.get('PRECURSOR_PURITY'),
                  chimeric_status=fields.get('QUALITY_CHIMERIC'), instrument=fields.get('SOURCE_INSTRUMENT'),
                  fragmentation=fields.get('FRAGMENTATION_METHOD'))
    return 'retained', record


def acquire_native(out, scratch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    report, identities = {}, set()
    filename = out / NATIVE_INDEX
    text_fields = ('source_file', 'library', 'polarity', 'adduct', 'smiles', 'inchikey', 'formula', 'usi', 'raw_file',
                   'feature_id', 'dataset', 'collision_energy', 'precursor_purity', 'chimeric_status', 'instrument',
                   'fragmentation')
    schema = pa.schema([(field, pa.string()) for field in text_fields] + [
        ('precursor_mz', pa.float64()), ('exact_mass', pa.float64()), ('scan', pa.int64()), ('peaks', pa.int64()),
    ])
    writer = None
    try:
        for name, pin in MS2_PINS.items():
            path = scratch / name
            details = download(path, pin)
            library, mode = name.split('_', 1)[1].removesuffix('_ms2.mgf').rsplit('_', 1)
            polarity = 'positive' if mode == 'pos' else 'negative'
            counts, rows = Counter(), []
            for status, row in native_rows(path, library, polarity):
                counts[status] += 1
                if row is not None:
                    rows.append(row)
                    identities.add(row['inchikey'][:14])
            if rows:
                table = pa.Table.from_pylist(rows, schema=schema)
                if writer is None:
                    writer = pq.ParquetWriter(filename, schema, compression='zstd')
                writer.write_table(table)
            report[name] = dict(details, library=library, polarity=polarity, counts=dict(counts))
            path.unlink()
            print(name, dict(counts), flush=True)
    finally:
        if writer is not None:
            writer.close()
    if not identities:
        raise ValueError('No native MS2 file passed the source audit')
    return dict(index_sha256=digest(filename), source_files=report, raw_connectivity_keys=len(identities),
                scope='Native single-MS2 metadata only. Raw connectivity and detection do not establish official identity, overlap, noncopy status or recall.')


def run(out, mode):
    import pyarrow as pa

    with TemporaryDirectory(prefix='msnlib-v8-', dir=out) as temp:
        scratch = Path(temp)
        raw = scratch / CATALOGUE
        source = download(raw, CATALOGUE_PIN)
        raw = raw.replace(out / CATALOGUE)
        catalogue = catalogue_report(raw, out)
        print(json.dumps(catalogue, ensure_ascii=False), flush=True)
        seal = dict(status='sealed', version='v8', zenodo_record=RECORD, published='2026-07-01',
                    license='CC-BY-4.0', paper='https://doi.org/10.1038/s41592-025-02813-0', mode=mode,
                    catalogue_source=source, catalogue=catalogue, all_18_author_ms2_pins=MS2_PINS,
                    pyarrow=pa.__version__, private=True, competition_submission=False, spectral_model_runs=0)
        if mode == 'native':
            seal['native_index'] = acquire_native(out, scratch)
        (out / SEAL).write_text(json.dumps(seal, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def build(out, mode):
    if mode not in ('catalogue', 'native'):
        raise ValueError('Unknown preparation mode')
    module = Path(__file__).read_text()
    program = module.replace("\nMODE = 'catalogue'\n", f'\nMODE = {mode!r}\n', 1)
    slug = f'enveda-075-msnlib-v8-{mode}'
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                    competition_sources=[], dataset_sources=[], kernel_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(ref=metadata['id'], source_sha256=sha256(program.encode()).hexdigest(),
                          mode=mode, output_seal=SEAL, source_url=f'{ORIGIN}/{CATALOGUE}/content')))


if __name__ == '__main__':
    if Path('/kaggle/working').is_dir():
        run(Path('/kaggle/working'), MODE)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--out', type=Path, required=True)
        parser.add_argument('--mode', choices=('catalogue', 'native'), default='catalogue')
        args = parser.parse_args()
        build(args.out, args.mode)
