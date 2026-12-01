"""Freeze the GNPS timsTOF releases and audit native positive collision-energy provenance."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
SLUG = 'enveda-075-timstof-gnps-native-ce'
SEAL = 'timstof_gnps_native_ce.json'
ROWS = 'timstof_gnps_native_ce_rows.json.gz'
CENSUS_SLUG = 'enveda-075-timstof-native-source-census'
CENSUS = 'timstof_native_source_census.json'
DONOR_SLUG = 'enveda-075-timstof-gnps-h-donors'
DONOR_SEAL = 'timstof_gnps_h_donors.json'
DONOR_ROWS = 'timstof_gnps_h_donor_rows.json.gz'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
LIBRARIES = ('GNPS-REFRAME-DRUG-CCS-LIBRARY', 'GNPS-ION-MOBILITY-LIBRARY-FILTERED')
CATALOG = 'https://library.gnps2.org/libraries'
ACQUISITION = 'https://ccms-ucsd.github.io/GNPSDocumentation/gnpslibraries/'
LICENSE = 'https://ccms-ucsd.github.io/GNPSDocumentation/browselibraries/#license'
MAX_BYTES = 100_000_000
ENERGY_KEYS = ('collisionenergy', 'collisionenergyvalue', 'ce', 'collisionenergyev', 'ceev')
UNIT_KEYS = ('collisionenergyunit', 'collisionenergyunits', 'ceunit', 'ceunits')
SOURCE_PINS = dict(zip(LIBRARIES, ('3ba3ec0e0425096404ea2fbd69887284ae8cc555a29f491cdc25474b5d8dcf53',
                                  '6920de8a4dc5bcf502313067102012eff9611f75c5f9cd71c5cc4c50321f4b33'), strict=True))


def normalized(record):
    entry = record.get('metadata')
    if isinstance(entry, str):
        entry = json.loads(entry)
    if isinstance(entry, list):
        entry = {item['key']: item.get('value') for item in entry if isinstance(item, dict) and 'key' in item}
    if 'metadata' in record and not isinstance(entry, dict):
        raise ValueError('Unable to decode the mirrored per-spectrum metadata object')
    flattened = {**record, **(entry or {})}
    return {re.sub('[^a-z0-9]', '', name.casefold()): value for name, value in flattened.items() if value is not None}


def values(record, keys):
    return list(dict.fromkeys(str(record[key]).strip() for key in keys if isinstance(record.get(key), (int, float, str))
                             and str(record[key]).strip().casefold() not in ('', 'n/a', 'nan', 'na', 'none', 'unknown')))


def source_records(name):
    urls = (f'https://library.gnps2.org/api/libraries/{name}/json',
            f'https://external.gnps2.org/gnpslibrary/{name}.json')
    attempts = []
    for url in urls:
        evidence = dict(url=url)
        attempts.append(evidence)
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as response:
                evidence.update(http_status=response.status_code, final_url=response.url)
                response.raise_for_status()
                raw = bytearray()
                for piece in response.iter_content(chunk_size=131072):
                    if len(raw) + len(piece) > MAX_BYTES:
                        raise ValueError('Pinned public library exceeds the input cap')
                    raw.extend(piece)
            result = json.loads(raw)
            if isinstance(result, dict):
                result = result['spectra']
            if not isinstance(result, list) or not result or not all(isinstance(item, dict) for item in result):
                raise ValueError('The source returned no GNPS spectrum roster')
            evidence.update(bytes=len(raw), sha256=sha256(raw).hexdigest(), records=len(result))
            return result, attempts
        except (requests.RequestException, OSError, ValueError, KeyError) as error:
            evidence['error_type'] = type(error).__name__
    return [], attempts


def scalar_ev(row):
    reported = values(row, ENERGY_KEYS)
    units = {val.casefold() for val in values(row, UNIT_KEYS)}
    if not reported:
        return 'missing', None
    if units - {'ev', 'electronvolt', 'electronvolts', 'electron volt', 'electron volts'}:
        return 'incompatible_units', None
    found = []
    for val in reported:
        match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)\s*(eV)?', val, flags=re.I)
        if not match:
            return 'range_or_non_scalar', None
        found.append((float(match[1]), bool(match[2])))
    if len({value for value, _ in found}) != 1:
        return 'conflicting_values', None
    implicit_ev = bool(values(row, ('collisionenergyev', 'ceev')))
    if not (units or implicit_ev or any(explicit for _, explicit in found)):
        return 'unit_missing', None
    ev = found[0][0]
    return ('native_scalar' if ev in (20, 40, 60) else 'other_scalar_ev'), ev


def inventory(name, records):
    counts, keys, fields, reasons, instruments, energy_display, raw_sources = (Counter() for _ in range(7))
    kept = []
    for original in records:
        row = normalized(original)
        fields.update(k for k, value in row.items() if value not in ('', 'N/A', 'n/a', 'None'))
        record_ids = values(row, ('spectrumid', 'libraryspectrumid', 'accession', 'spectrumaccession', 'id'))
        raw_adduct = values(row, ('adduct', 'precursortype'))
        adduct = {re.sub(r'\s+', '', value).casefold() for value in raw_adduct}
        instrument = values(row, ('instrument', 'instrumenttype', 'instrumentname', 'massspectrometer', 'msinstrument', 'msinstrumenttype'))
        polarity = {value.casefold() for value in values(row, ('ionmode', 'polarity', 'ionizationmode'))}
        key_literals = values(row, ('inchikey', 'inchikeysmiles', 'inchikeyinchi', 'smilesinchikey', 'inchiinchikey', 'inchikey2d'))
        key_set = {key[:14] for key in key_literals if re.fullmatch(r'[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?', key)}
        raw = values(row, ('usi', 'universalspectrumidentifier', 'sourceusi', 'sourceinstrumentusi', 'originalusi', 'sourcefile', 'filename',
                           'sourcefilename', 'datasetaccession', 'massiveid', 'sourceaccession', 'scan', 'scanid'))
        usis = [item for item in raw if re.fullmatch(r'mzspec:(?:MSV\d{9}|PXD\d{6}):[^:]+:(?:scan|index|nativeId):[^:]+(?::.*)?', item)]
        raw_sources['explicit_dataset_or_acquisition_usi'] += any(re.fullmatch(r'(?:MSV\d{9}|PXD\d{6})', item) for item in raw) or bool(usis)
        raw_sources['explicit_acquisition_usi'] += bool(usis)
        raw_sources['named_source_field'] += bool(raw)
        energy, ev = scalar_ev(row)
        reasons[energy] += 1
        energy_display.update(values(row, ENERGY_KEYS))
        instruments.update(instrument or ['(missing)'])
        row_tims = any('timstof' in re.sub('[^a-z0-9]', '', value.casefold()) for value in instrument)
        counts.update(records=1, unique_structure_key=int(len(key_set) == 1), literal_protonated=int(adduct == {'[m+h]+'}),
                      explicit_tims_row=int(row_tims), explicit_positive_row=int(polarity in ({'positive'}, {'pos'}, {'+'})))
        if len(key_set) != 1:
            continue
        key = next(iter(key_set))
        keys[key] += 1
        if adduct != {'[m+h]+'} or polarity - {'positive', 'pos', '+'}:
            continue
        counts['protonated_with_structure'] += 1
        if energy != 'native_scalar':
            continue
        counts['protonated_structure_with_literal_scalar_20_40_60_ev'] += 1
        counts['protonated_literal_native_with_acquisition_usi'] += bool(usis)
        precursor = values(row, ('precursormz', 'precursor', 'pepmass'))
        if len(record_ids) == 1 and len(precursor) == 1:
            kept.append(dict(library=name, id=record_ids[0], key14=key,
                             smiles=values(row, ('smiles', 'structure'))[:1], precursor=precursor[0], ev=ev,
                             explicit_row_tims=row_tims, raw_acquisition_bound=bool(usis),
                             raw_acquisition_sha256=sha256('\n'.join(sorted(usis)).encode()).hexdigest() if usis else None))
    output = dict(counts=dict(counts), distinct_keys=len(keys), unique_native_keys=len({row['key14'] for row in kept}),
                  energy_provenance=dict(reasons), energy_values=dict(energy_display.most_common(20)),
                  instrument_values=dict(instruments.most_common(20)), acquisition_provenance=dict(raw_sources),
                  visible_fields=dict(fields), source_name=name)
    return output, kept


def run(out):
    reports, projected = {}, []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, (records, attempts) in zip(LIBRARIES, pool.map(source_records, LIBRARIES), strict=True):
            report, rows = inventory(name, records)
            reports[name] = dict(report, acquisition_attempts=attempts,
                                 same_source_bytes_as_v1=any(item.get('sha256') == SOURCE_PINS[name] for item in attempts))
            projected.extend(rows)
    payload = (json.dumps(projected, sort_keys=True, allow_nan=False) + '\n').encode()
    data = gzip.compress(payload, mtime=0)
    (out / ROWS).write_bytes(data)
    result = dict(status='inventory_complete' if all(r['counts'].get('records') for r in reports.values()) else 'partial_inventory',
                  sources=reports, catalog=CATALOG, acquisition_description=ACQUISITION, license=LICENSE,
                  source_only=True, no_labels_from_competition=True, competition_submission=False,
                  measured_peaks_exported=False, metadata_rows=len(projected), metadata_sha256=sha256(data).hexdigest(),
                  rule='Require a literal protonated adduct, distinct 2D key, and row-level single 20/40/60 eV. '
                       'The publisher method and a library identifier do not bind CE or raw acquisition for a row.')
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], metadata_rows=len(projected),
                          sources={name: report['counts'] for name, report in reports.items()})), flush=True)


def public_donor(original, library, counts):
    row = normalized(original)
    precursor = values(row, ('pepmassexperimental',)) or values(row, ('pepmass',))
    quality = {item.casefold() for item in values(row, ('libraryquality',))}
    counts.update('quality_' + item for item in quality)
    adduct = {re.sub(r'\s+', '', item).casefold() for item in values(row, ('adduct', 'precursortype'))}
    if adduct != {'[m+h]+'} or quality not in ({'gold'}, {'1'}):
        return None
    polarity = {item.casefold() for item in values(row, ('ionmode', 'polarity', 'ionizationmode'))}
    if polarity not in ({'positive'}, {'pos'}, {'+'}) or set(values(row, ('mslevel',))) != {'2'}:
        return None
    structure = values(row, ('smiles',))
    ccms = [item for item in values(row, ('spectrumid', 'accession')) if re.fullmatch(r'CCMSLIB[0-9]+', item)]
    file = values(row, ('filename', 'sourcefilename'))
    if len(structure) != 1 or len(ccms) != 1 or len(precursor) != 1:
        counts['missing_original_identifiers'] += 1
        return None
    if any(re.search(r'\b(?:nist\d*|mzcloud|casmi)\b', item, flags=re.I) for item in file):
        counts['blocked_library_origin'] += 1
        return None
    peaks = original.get('peaks', original.get('peaks_json', []))
    try:
        if isinstance(peaks, str):
            peaks = json.loads(peaks)
        pairs = [(float(mz), float(intensity)) for mz, intensity in peaks]
        mass = float(precursor[0])
    except (ValueError, TypeError):
        counts['bad_peaks_or_precursor'] += 1
        return None
    if not (isfinite(mass) and mass > 0 and len(pairs) >= 4
            and all(isfinite(mz) and isfinite(i) and mz > 0 and i >= 0 for mz, i in pairs)):
        counts['bad_peaks_or_precursor'] += 1
        return None
    counts['positive_protonated_gold_ms2'] += 1
    return dict(library=library, id=ccms[0], smiles=structure[0], precursor=mass, peaks=pairs,
                spectrum_file=file[0] if len(file) == 1 else None)


def donor_asset(out):
    reports, records = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, (items, attempts) in zip(LIBRARIES, pool.map(source_records, LIBRARIES), strict=True):
            if not any(item.get('sha256') == SOURCE_PINS[name] for item in attempts):
                raise ValueError('The exact publisher bytes used by the native CE audit changed')
            counts, files, instrument = Counter(), Counter(), Counter()
            for item in items:
                row = normalized(item)
                files.update(values(row, ('filename', 'sourcefilename')))
                instrument.update(values(row, ('sourceinstrument',)))
                donor = public_donor(item, name, counts)
                if donor is not None:
                    key = donor['id']
                    if key in records and (records[key]['smiles'], records[key]['precursor'], records[key]['peaks']) != (
                            donor['smiles'], donor['precursor'], donor['peaks']):
                        raise ValueError('One GNPS accession has incompatible directly published spectra')
                    records.setdefault(key, donor)
            reports[name] = dict(records=len(items), counts=dict(counts), distinct_source_filenames=len(files),
                                 explicit_d_file_records=sum(n for f, n in files.items() if f.casefold().endswith('.d')),
                                 source_filename_examples=dict(files.most_common(4)), source_instrument=dict(instrument.most_common(10)),
                                 source_sha256=SOURCE_PINS[name])
    payload = (json.dumps([records[key] for key in sorted(records)], sort_keys=True, allow_nan=False) + '\n').encode()
    data = gzip.compress(payload, mtime=0)
    (out / DONOR_ROWS).write_bytes(data)
    result = dict(status='donor_asset', sources=reports, catalog=CATALOG, acquisition_description=ACQUISITION,
                  license=LICENSE, source_only=True, no_labels_from_competition=True, competition_submission=False,
                  measured_peaks_exported=True, donor_rows=len(records), payload_sha256=sha256(data).hexdigest(),
                  rule='Direct GNPS Standard gold [M+H]+ positive MS2 with a source record, measured peaks and usable precursor. '
                       'The records do not establish row-level CE, raw acquisition independence or external model exposure.')
    (out / DONOR_SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], donor_rows=len(records), sources=reports)), flush=True)


def train_census(inputs, out):
    import pyarrow.parquet as pq

    columns = ['ingest_lib', 'inchikey14', 'adduct', 'instrument_type', 'ionization_mode', 'collision_energy_orig',
               'collision_energy_ev', 'collision_energy_orig_units']
    table = pq.read_table(verified_train(inputs), columns=columns, filters=[('instrument_type', '=', DOMAIN[0])])
    eligible, grouped = defaultdict(dict), defaultdict(dict)
    counters, energy_shapes = defaultdict(Counter), defaultdict(Counter)
    by_identity = defaultdict(set)
    for batch in table.to_batches(max_chunksize=32768):
        for row in batch.to_pylist():
            source, key14 = row['ingest_lib'] or '(missing)', row['inchikey14']
            counters[source]['timsTOF_rows'] += 1
            if row['adduct'] != DOMAIN[1] or row['ionization_mode'] != DOMAIN[2]:
                continue
            counters[source]['protonated_positive_rows'] += 1
            if not key14 or not re.fullmatch(r'[A-Z]{14}', key14):
                counters[source]['missing_2d_key'] += 1
                continue
            scan = {key: row[col] for key, col in PHYSICAL_CE}
            if in_c41_domain(((0, scan),)):
                ev = native_key(scan)[1]
                energy_shapes[source][str(ev)] += 1
                eligible[source].setdefault(key14, set()).add(ev)
                by_identity[key14].add(source)
            else:
                grouped[source][key14] = True
                counters[source]['nonnative_protonated_rows'] += 1
    spectra_sources = {}
    for source, counter in sorted(counters.items()):
        qualified = eligible[source]
        fully_native = {key: energies for key, energies in qualified.items() if key not in grouped[source]}
        exact = Counter(len(evs) for evs in qualified.values())
        native_group = Counter(len(evs) for evs in fully_native.values())
        spectra_sources[source] = dict(counter, exact_native_rows=sum(energy_shapes[source].values()),
                                      exact_native_rows_by_ev=dict(energy_shapes[source]),
                                      any_exact_native_groups=len(qualified), groups_by_distinct_evs=dict(exact),
                                      fully_native_protonated_groups=len(fully_native),
                                      fully_native_groups_by_distinct_evs=dict(native_group),
                                      native_keys_unique_to_source=sum(len(by_identity[k]) == 1 for k in fully_native),
                                      native_keys_shared_with_another_source=sum(len(by_identity[k]) > 1 for k in fully_native))
    result = dict(status='train_metadata_census', train_sha256=TRAIN_SHA, examined_rows=table.num_rows,
                  checks=columns, acquisition_groups='ingest_lib + raw 2D InChIKey + positive [M+H]+',
                  fully_native='Every positive protonated scan for the source and key must pass the production CE rule.',
                  sources=spectra_sources, no_test_read=True, peak_arrays_decoded=False, ranking_evaluated=False,
                  cross_source_key_overlap_is_not_independent_acquisition=True, competition_submission=False)
    (out / CENSUS).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(dict(rows=table.num_rows, sources=len(spectra_sources)), allow_nan=False), flush=True)


def build(out, owner, stage):
    from runpy import run_path

    if stage in ('source', 'donor'):
        slug, seal = (SLUG, SEAL) if stage == 'source' else (DONOR_SLUG, DONOR_SEAL)
        imports = ('from collections import Counter\nfrom concurrent.futures import ThreadPoolExecutor\n'
                   'import gzip,json,re\nfrom hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\nimport requests')
        constants = ('LIBRARIES', 'CATALOG', 'ACQUISITION', 'LICENSE', 'MAX_BYTES', 'ENERGY_KEYS', 'UNIT_KEYS', 'SOURCE_PINS', 'SEAL', 'ROWS')
        routines = (normalized, values, source_records, scalar_ev, inventory, run)
        if stage == 'donor':
            constants += ('DONOR_SEAL', 'DONOR_ROWS')
            routines = (normalized, values, source_records, public_donor, donor_asset)
        code = '\n\n'.join((imports, '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
                             *map(getsource, routines), f'{routines[-1].__name__}(Path("/kaggle/working"))')) + '\n'
    else:
        import sys

        slug, seal = CENSUS_SLUG, CENSUS
        directory = HERE.parent / 'source_rank_fusion'
        sys.path.insert(0, str(directory))
        from production_v80_c41_precedence import DOMAIN, ENERGIES, in_c41_domain
        from production_v80_archived_pooled_head import PHYSICAL_FIELDS
        from real_trace_build import functions
        from v80_split_acquisition_physics import native_key

        train = HERE / 'mfam_timstof_holdout_eligibility.py'
        train_pin = run_path(str(train))['TRAIN_SHA']
        columns = set(('instrument', 'adduct', 'mode', 'ce_ev', 'ce_orig', 'ce_units'))
        fields = tuple((key, value) for key, value in PHYSICAL_FIELDS if key in columns)
        if set(dict(fields).values()) != {'adduct', 'instrument_type', 'ionization_mode', 'collision_energy_orig',
                                         'collision_energy_ev', 'collision_energy_orig_units'}:
            raise ValueError('Missing exact production metadata tuples')
        imports = ('from collections import Counter,defaultdict\nfrom hashlib import file_digest\n'
                   'import json,re\nfrom math import isfinite\nfrom pathlib import Path')
        constants = dict(CENSUS=CENSUS, DOMAIN=DOMAIN, ENERGIES=ENERGIES, TRAIN_SHA=train_pin, PHYSICAL_CE=fields)
        code = '\n\n'.join((imports, '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                              functions(train, ('verified_train',)),
                              *map(getsource, (native_key, in_c41_domain, train_census)),
                              'train_census(Path("/kaggle/input"),Path("/kaggle/working"))')) + '\n'
    compile(code, slug, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=stage in ('source', 'donor'),
                    competition_sources=[COMPETITION] if stage == 'train-census' else [],
                    kernel_sources=[], dataset_sources=[], docker_image=image)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{slug}/{2 if stage == "source" else 1}', seal=seal, runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default=OWNER, choices=('zhuating', 'qingyu1232', 'ccjjllt', 'jiyujia'))
    parser.add_argument('--stage', choices=('source', 'train-census', 'donor'), default='source')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
