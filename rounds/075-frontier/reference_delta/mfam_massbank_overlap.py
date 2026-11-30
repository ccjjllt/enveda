"""Compare sealed mFam records against the existing offline reference assets."""

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from runpy import run_path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = f'{OWNER}/enveda-075-mfam-baseline-overlap'
CENSUS = f'{OWNER}/enveda-075-mfam-massbank-census/1'
COMP = 'enveda-casmi26-molecule-id-mass-spectra'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
APEX = ('taeyangg4/casmi26-extlib-gnps-full/1', 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1')
RESULT = 'mfam_massbank_overlap.json'
FLAGS = 'mfam_massbank_overlap_flags.json'
ACCESSION = re.compile(r'(?<![\w-])MSBNK-mFam-[a-z0-9_-]+(?![\w-])', re.I)
SPLASH = re.compile(r'\bsplash10-[a-z0-9]+-[a-z0-9]+-[a-z0-9]+\b', re.I)
DONOR = re.compile(r'\bmfam\b', re.I)
TIMSTOF = re.compile(r'\btims\s*-?\s*tof(?:\b|[0-9])', re.I)
INCHIKEY = re.compile(r'[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?')
SCHEMA = {
    'accession': ('accession', 'accession_id', 'record_id', 'source_record_id', 'spectrum_id', 'library_id',
                  'spectrumid', 'library_record_id', 'massbank_id', 'native_id', 'identifier', 'id'),
    'splash': ('splash', 'splash_id', 'spectrum_splash', 'spectral_splash'),
    'donor': ('ingest_lib', 'source', 'source_library', 'library', 'library_name', 'dataset', 'dataset_id',
              'collection', 'contributor', 'source_origin', 'source_database', 'source_dataset', 'authors',
              'acquisition_institution', 'source_institution'),
    'smiles': ('normalized_smiles', 'canonical_smiles', 'smiles', 'isomeric_smiles', 'structure_smiles'),
    'inchikey': ('inchikey14', 'inchikey', 'inchi_key', 'inchikey_14'),
    'instrument': ('instrument_type', 'instrument', 'instrument_name', 'mass_analyzer', 'instrument_model'),
    'adduct': ('adduct', 'precursor_type', 'precursor_adduct', 'ion_type'),
    'energy': ('collision_energy_orig', 'collision_energy_ev', 'collision_energy', 'collisionenergy'),
    'energy_unit': ('collision_energy_orig_units', 'collision_energy_units', 'collision_energy_unit', 'ce_units'),
    'subset': ('is_casmi_subset',),
}
FLAGS_LIST = ('accession', 'splash', 'raw_connectivity', 'identity', 'identity_adduct', 'identity_instrument_documented',
              'identity_adduct_timstof', 'identity_adduct_timstof_ev')


def strings(item):
    if isinstance(item, str):
        yield item.strip()
    elif isinstance(item, (tuple, list)):
        for value in item:
            yield from strings(value)


def first_strings(row, fields):
    for field in fields:
        values = [item for item in strings(row[field]) if item]
        if values:
            return values
    return []


def energy(values, units=(), native_ev=False):
    if not isinstance(values, (tuple, list)):
        values = [values]
    if not isinstance(units, (tuple, list)):
        units = [units]
    explicit_ev = native_ev or bool(units and units[0] and str(units[0]).strip().casefold() == 'ev')
    if len(values) != 1 or len(units) > 1 or values[0] is None or isinstance(values[0], bool):
        return None
    pattern = r'(\d+(?:\.\d+)?)\s*(ev)?' if explicit_ev else r'(\d+(?:\.\d+)?)\s*(ev)'
    match = re.fullmatch(pattern, str(values[0]).strip(), re.I)
    return float(match[1]) if match else None


def energy_field(row, fields):
    units = next((row[field] for field in fields['energy_unit'] if row[field] is not None), ())
    found = {value for field in fields['energy'] if row[field] is not None
             if (value := energy(row[field], units, field.casefold() == 'collision_energy_ev')) is not None}
    return next(iter(found)) if len(found) == 1 else None


def source_rows(inputs, pins, identify):
    path = file_for(inputs, CENSUS, 'mfam_massbank_census.json')
    seal = json.loads(checked(path, pins['census']))
    if (seal['status'], seal['source_commit'], seal['payload']) != (
            'inventoried', pins['commit'], dict(file=pins['payload_name'], sha256=pins['payload'])):
        raise ValueError('Unexpected versioned mFam source seal')
    rows = json.loads(checked(path.with_name(pins['payload_name']), pins['payload']))
    if (len(rows) != 252 or len({r['accession'] for r in rows}) != 252
            or len({r['structure_key'] for r in rows}) != 146
            or not all(ACCESSION.fullmatch(r['accession']) and r['explicit_ev']
                       and TIMSTOF.search(r['instrument'] or r['instrument_type'] or '') for r in rows)):
        raise ValueError('Unexpected retained mFam record population')
    return {row['accession']: dict(identity=identify(row['smiles']), raw=row['structure_key'],
                                  splash=str(row['splash'] or '').casefold(), adduct=adduct(row['adduct']),
                                  ev=energy(row['collision_energy'])) for row in rows}


def overlap(path, rows, identify):
    from rdkit import Chem

    parquet = pq.ParquetFile(path)
    columns = {name.casefold(): name for name in parquet.schema_arrow.names}
    fields = {kind: [columns[name] for name in keys if name in columns] for kind, keys in SCHEMA.items()}
    needed = sorted({field for keys in fields.values() for field in keys})
    if not fields['smiles']:
        raise ValueError('Reference asset has no recognizable structure column')
    by_id = defaultdict(set)
    by_ink = defaultdict(set)
    by_splash = defaultdict(set)
    by_accession = {key.casefold(): key for key in rows}
    for key, row in rows.items():
        by_ink[row['raw']].add(key)
        if row['splash']:
            by_splash[row['splash']].add(key)
        if row['identity'] is not None:
            by_id[row['identity']].add(key)
    compositions = {pair[1] for pair in by_id}
    counts = Counter()
    matched = {kind: set() for kind in FLAGS_LIST}

    @lru_cache(maxsize=350000)
    def screen(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
        except (ValueError, RuntimeError, TypeError):
            return False, None
        if mol is None:
            return False, None
        composition = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms()
                                           if a.GetSymbol() != 'H').items()))
        return True, identify(smiles) if composition in compositions else None

    for batch in parquet.iter_batches(columns=needed, batch_size=4096):
        for row in batch.to_pylist():
            counts['rows_scanned'] += 1
            donors = [val for col in fields['donor'] for val in strings(row[col]) if val]
            if any('nist' in value.casefold() for value in donors) or any(row[col] is True for col in fields['subset']):
                counts['excluded_nist_or_casmi_subset'] += 1
                continue
            counts['rows_eligible'] += 1
            counts['rows_with_donor_metadata'] += bool(donors)
            row_accessions = [value for col in fields['accession'] for value in strings(row[col]) if value]
            has_accession = any(value.strip() for value in row_accessions)
            recognized = {match.casefold() for value in row_accessions for match in ACCESSION.findall(value)}
            counts['rows_with_id_metadata'] += has_accession
            counts['rows_with_recognizable_mfam_accession'] += bool(recognized)
            counts['rows_with_mfam_donor'] += any(DONOR.search(value) for value in donors)
            matched['accession'].update(by_accession[value] for value in recognized & by_accession.keys())

            splashes = {match.casefold() for col in fields['splash'] for value in strings(row[col])
                        for match in SPLASH.findall(value)}
            counts['rows_with_splash'] += bool(splashes)
            for value in splashes:
                matched['splash'].update(by_splash.get(value, ()))
            keys = {value[:14] for col in fields['inchikey'] for value in strings(row[col])
                    if INCHIKEY.fullmatch(value)}
            counts['rows_with_raw_connectivity'] += bool(keys)
            for value in keys:
                matched['raw_connectivity'].update(by_ink.get(value, ()))

            options = first_strings(row, fields['smiles'])
            if len(options) != 1:
                counts['rows_missing_unique_smiles'] += 1
                continue
            parsed, key = screen(options[0])
            counts['rows_unparseable_smiles'] += not parsed
            hits = by_id.get(key)
            if not hits:
                continue
            counts['rows_with_matching_normalized_identity'] += 1
            matched['identity'].update(hits)
            add = {adduct(value) for col in fields['adduct'] for value in strings(row[col]) if value}
            instruments = {value for col in fields['instrument'] for value in strings(row[col]) if value}
            has_instrument = bool(instruments)
            tims = any(TIMSTOF.search(value) for value in instruments)
            observed_ev = energy_field(row, fields) if tims else None
            counts['identity_hit_rows_missing_adduct'] += len(add) != 1
            counts['identity_hit_rows_missing_instrument'] += not has_instrument
            counts['identity_hit_rows_tims_without_explicit_ev'] += tims and observed_ev is None
            if has_instrument:
                matched['identity_instrument_documented'].update(hits)
            if len(add) != 1:
                continue
            row_adduct = next(iter(add))
            ion_hits = {accession for accession in hits if rows[accession]['adduct'] == row_adduct}
            matched['identity_adduct'].update(ion_hits)
            if tims:
                matched['identity_adduct_timstof'].update(ion_hits)
                if observed_ev is not None:
                    matched['identity_adduct_timstof_ev'].update(
                        accession for accession in ion_hits if rows[accession]['ev'] == observed_ev)

    if counts['rows_scanned'] != parquet.metadata.num_rows:
        raise ValueError('Not all reference metadata rows were scanned')
    return matched, dict(fields=fields, counts=dict(counts), matches={key: len(value) for key, value in matched.items()},
                         matched_structures={key: len({rows[a]['identity'] for a in values if rows[a]['identity'] is not None})
                                             for key, values in matched.items()})


def run(pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = source_rows(inputs, pins, identify)
    flags = {key: {} for key in rows}
    reports, unions = {}, defaultdict(set)
    for key, ref, filename, want in (
            ('APEX_GNPS', APEX[0], 'ext_meta.parquet', pins['apex_a']),
            ('APEX_MassBank', APEX[1], 'spectra.parquet', pins['apex_b']),
            ('official_train', f'kaggle/{COMP}', 'train.parquet', TRAIN_PIN),
    ):
        path = file_for(inputs, ref, filename)
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != want:
                raise ValueError(f'Reference metadata SHA changed: {key}')
        matched, report = overlap(path, rows, identify)
        reports[key] = dict(ref=ref, sha256=want, **report)
        for accession in rows:
            flags[accession][key] = [kind for kind in FLAGS_LIST if accession in matched[kind]]
        for kind, values in matched.items():
            unions[kind].update(values)
        print(key, 'retained matching metadata', report['matches'], flush=True)
    available = {accession for accession, row in rows.items() if row['identity'] is not None}
    union_count = {key: len(values) for key, values in unions.items()}
    report = dict(status='scanned', source_ref=CENSUS, census_seal_sha256=pins['census'],
                  source_payload_sha256=pins['payload'], source_commit=pins['commit'], census_records=len(rows),
                  source_metric_usable_records=len(available),
                  source_metric_structures=len({rows[a]['identity'] for a in available}),
                  source_records_with_splash=sum(bool(SPLASH.fullmatch(row['splash'])) for row in rows.values()),
                  banks=reports,
                  union_matching_records=union_count,
                  union_matching_metric_structures={key: len({rows[a]['identity'] for a in values & available})
                                                    for key, values in unions.items()},
                  no_metadata_identity_match_records=len(available - unions['identity']),
                  no_metadata_identity_match_structures=len({rows[a]['identity'] for a in available - unions['identity']}),
                  positive_protonated_records=sum(row['adduct'] == '[M+H]+' for row in rows.values()),
                  positive_protonated_matches={key: sum(rows[a]['adduct'] == '[M+H]+' for a in values)
                                                for key, values in unions.items()},
                  competition_submission=False, inventory_only=True,
                  interpretation='ID and SPLASH matching require explicit baseline fields. Structural overlap uses the '
                                 'competition metric on parsable SMILES, with structure-only matching distinct from '
                                 'acquisition metadata. Unknown instrument/adduct/energy are not affirmative matches. '
                                 'A metadata absence is not a spectral novelty claim. No query or peak arrays were read.')
    report['flags'] = dict(file=FLAGS, sha256=emit(out / FLAGS, flags))
    emit(out / RESULT, report)


def build(out):
    fusion = HERE.parent / 'source_rank_fusion'
    funcs = run_path(str(fusion / 'real_trace_build.py'))['functions']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    apex = next(ast.literal_eval(node.value) for node in ast.parse((HERE / 'zenotof_apex.py').read_text()).body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PINS' for t in node.targets))
    census = json.loads((HERE.parents[2] / 'data/references/075-mfam-massbank-census-2026-11-30.json').read_text())
    result = census['result']
    if (census['ref'], census['status'], census['kaggle_status'], result['status']) != (
            CENSUS, 'VERIFIED_CENSUS', 'COMPLETE', 'inventoried'):
        raise ValueError('Expected verified author mFam census')
    pins = dict(census=census['aggregate_sha256'], payload=result['payload']['sha256'],
                payload_name=result['payload']['file'], commit=result['source_commit'],
                apex_a=apex['ext_meta.parquet'], apex_b=apex['spectra.parquet'])
    program = '\n\n'.join((
        Path(__file__).read_text().split('\ndef build(out):', 1)[0],
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        'import pyarrow.parquet as pq',
        funcs(fusion / 'sim_pair_real_blind.py', ('checked', 'file_for')),
        funcs(HERE / 'multims2_reference_probe.py', ('emit', 'adduct')),
        funcs(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        f'run({pins!r})',
    )) + '\n'
    compile(program, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=SLUG, title='Enveda 075 mFam baseline overlap', code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[COMP], kernel_sources=[CENSUS], dataset_sources=[common['WHEEL'] + '/1', *APEX],
                docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=SLUG + '/1', runtime_sha256=sha256(program.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), output=RESULT, pins=pins)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), indent=2))
