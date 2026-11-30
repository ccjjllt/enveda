"""Audit original mFam method metadata at exact accessions in pinned APEX MassBank."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = f'{OWNER}/enveda-075-mfam-baseline-overlap'
CENSUS = f'{OWNER}/enveda-075-mfam-massbank-census/1'
BANK = 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1'
RESULT = 'mfam_massbank_overlap.json'
METADATA = 'mfam_apex_acquisition_metadata.json'
POLARITIES = {'positive': 'positive', 'pos': 'positive', '+': 'positive',
              'negative': 'negative', 'neg': 'negative', '-': 'negative'}


def author_rows(pins, identify):
    seal_path = file_for(inputs, CENSUS, 'mfam_massbank_census.json')
    seal = json.loads(checked(seal_path, pins['census']))
    if (seal['status'], seal['source_commit'], seal['payload'], seal['competition_submission']) != (
            'inventoried', pins['commit'], dict(file=pins['name'], sha256=pins['payload']), False):
        raise ValueError('Changed exact public mFam census')
    rows = json.loads(checked(seal_path.with_name(pins['name']), pins['payload']))
    result = {}
    for item in rows:
        key = item['accession'].casefold()
        amount = energy(item['collision_energy'])
        if (key in result or ACCESSION.fullmatch(item['accession']) is None
                or not TIMSTOF.search(item['instrument'] or '') or item['license'] != 'CC BY'
                or item['ion_mode'].casefold() not in POLARITIES or amount is None or not item['explicit_ev']):
            raise ValueError('Unexpected retained author accession or acquisition')
        result[key] = dict(accession=item['accession'], identity=identify(item['smiles']),
                           adduct=adduct(item['adduct']), polarity=item['ion_mode'].casefold(),
                           instrument=item['instrument'], ev=amount, splash=(item['splash'] or '').casefold())
    if len(result) != pins['records']:
        raise ValueError('Changed author metadata roster')
    return result


def compare(expected, observed):
    if expected in (None, '') or not observed:
        return 'missing'
    if len(observed) > 1:
        return 'conflicting'
    return 'same' if expected in observed else 'different'


def compare_row(source, row, fields, identify):
    def values(kind):
        return {value for column in fields[kind] for value in strings(row[column]) if value}

    smiles = first_strings(row, fields['smiles'])
    keys = {key for value in smiles if (key := identify(value)) is not None}
    ions = {adduct(value) for value in values('adduct')} - {''}
    polarities = {POLARITIES[value.casefold()] for value in values('polarity') if value.casefold() in POLARITIES}
    instruments = values('instrument')
    is_tims = any(TIMSTOF.search(value) for value in instruments)
    is_conflicting = any(OTHER_INSTRUMENT.search(value) for value in instruments)
    if is_tims and is_conflicting:
        instrument_state = 'conflicting'
    elif is_tims:
        instrument_state = 'same_family'
    elif is_conflicting:
        instrument_state = 'different'
    elif instruments:
        instrument_state = 'generic_or_unverified'
    else:
        instrument_state = 'missing'
    units = next((row[column] for column in fields['energy_unit'] if row[column] is not None), ())
    energies = {value for column in fields['energy'] if row[column] is not None
                if (value := energy(row[column], units, column.casefold() == 'collision_energy_ev')) is not None}
    splashes = {match.casefold() for value in values('splash') for match in SPLASH.findall(value)}
    return dict(identity=compare(source['identity'], keys), adduct=compare(source['adduct'], ions),
                polarity=compare(source['polarity'], polarities), instrument=instrument_state,
                collision_ev=compare(source['ev'], energies), splash=compare(source['splash'], splashes))


def scan_bank(path, authors, identify):
    bank = pq.ParquetFile(path)
    columns = {name.casefold(): name for name in bank.schema_arrow.names}
    fields = {kind: [columns[key] for key in kinds if key in columns] for kind, kinds in SCHEMA.items()}
    if not (fields['accession'] and fields['smiles'] and fields['adduct']):
        raise ValueError('Missing accession, structure or ion in pinned MassBank metadata')
    needed = sorted({column for selected in fields.values() for column in selected})
    exact = {key: [] for key in authors}
    count, skipped = 0, 0
    for batch in bank.iter_batches(columns=needed, batch_size=4096):
        for row in batch.to_pylist():
            position = count
            count += 1
            donors = [text for column in fields['donor'] for text in strings(row[column])]
            if (any('nist' in text.casefold() for text in donors)
                    or any(row[column] is True for column in fields['subset'])):
                skipped += 1
                continue
            accessions = {match.casefold() for column in fields['accession'] for text in strings(row[column])
                          for match in ACCESSION.findall(text)}
            for key in accessions & authors.keys():
                exact[key].append(dict(row_index=position, single_accession=len(accessions) == 1,
                                       **compare_row(authors[key], row, fields, identify)))
    if count != bank.metadata.num_rows:
        raise ValueError('Incomplete APEX MassBank metadata scan')
    return exact, fields, count, skipped


def run_join(pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    authors = author_rows(pins, identify)
    bank = file_for(inputs, BANK, 'spectra.parquet')
    with bank.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != pins['apex']:
            raise ValueError('Changed pinned APEX MassBank asset')
    exact, fields, count, skipped = scan_bank(bank, authors, identify)
    states = defaultdict(Counter)
    directly_qualified, attach, payload = Counter(), Counter(), []
    matched = sum(bool(rows) for rows in exact.values())
    for key, rows in sorted(exact.items()):
        if not rows:
            continue
        author = authors[key]
        fields_state = {}
        for field in ('identity', 'adduct', 'polarity', 'instrument', 'collision_ev', 'splash'):
            observed = {row[field] for row in rows} - {'missing'}
            state = 'missing' if not observed else next(iter(observed)) if len(observed) == 1 else 'mixed'
            fields_state[field] = state
            states[field][state] += 1
        usable_rows = []
        if not any(row[field] in ('different', 'conflicting') for row in rows for field in fields_state):
            for row in rows:
                if row['identity'] != 'same' or row['adduct'] != 'same' or not row['single_accession']:
                    continue
                usable_rows.append(row['row_index'])
                directly_qualified['rows'] += (row['polarity'], row['instrument'], row['collision_ev']) == (
                    'same', 'same_family', 'same')
        if usable_rows:
            attach['accessions'] += 1
            attach['rows'] += len(usable_rows)
            attach[author['adduct']] += 1
            payload.append(dict(accession=author['accession'], row_indices=usable_rows,
                                adduct=author['adduct'], ion_mode=author['polarity'],
                                instrument=author['instrument'], collision_energy_ev=author['ev'],
                                source_splash=author['splash'], prior_metadata=fields_state))
    out.mkdir(parents=True, exist_ok=True)
    metadata_sha = emit(out / METADATA, payload)
    report = dict(status='scanned', census_records=len(authors), source_ref=CENSUS,
                  census_seal_sha256=pins['census'], source_payload_sha256=pins['payload'], source_commit=pins['commit'],
                  bank_ref=BANK, bank_sha256=pins['apex'], rows_scanned=count, exclusions=skipped,
                  exact_accession_matches=matched, exact_accession_rows=sum(map(len, exact.values())),
                  incidence=dict(states), field_coverage=fields, directly_qualified_rows=directly_qualified['rows'],
                  author_metadata_attachment=dict(attach), metadata=dict(file=METADATA, sha256=metadata_sha),
                  competition_submission=False, inventory_only=True, evaluated_queries=0,
                  scope='Exact accession plus metric identity and adduct supports joining author acquisition metadata. '
                        'Known explicit conflicts abstain. No peak arrays or competition inputs are read.')
    emit(out / RESULT, report)


def build(out):
    import ast

    fusion = HERE.parent / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    previous = run_path(str(HERE / 'mfam_massbank_overlap.py'), run_name='mFamOverlap')
    observed = previous['SCHEMA']
    fields = {kind: columns for kind, columns in observed.items() if kind != 'inchikey'}
    fields['polarity'] = ('ion_mode', 'ionization_mode', 'polarity', 'ionmode')
    apex = next(ast.literal_eval(node.value) for node in ast.parse((HERE / 'zenotof_apex.py').read_text()).body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PINS' for t in node.targets))
    census = json.loads((HERE.parents[2] / 'data/references/075-mfam-massbank-census-2026-11-30.json').read_text())
    result = census['result']
    if (census['ref'], census['status'], census['kaggle_status'], result['status']) != (
            CENSUS, 'VERIFIED_CENSUS', 'COMPLETE', 'inventoried'):
        raise ValueError('Expected verified author mFam census')
    pins = dict(census=census['aggregate_sha256'], payload=result['payload']['sha256'],
                name=result['payload']['file'], commit=result['source_commit'],
                records=result['retained']['records'], apex=apex['spectra.parquet'])
    program = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
        'import json, re, subprocess, sys\nfrom pathlib import Path\nimport pyarrow.parquet as pq\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in ('CENSUS', 'BANK', 'RESULT', 'METADATA', 'POLARITIES')),
        '\n'.join(f'{name} = re.compile({previous[name].pattern!r}, re.I)' for name in ('ACCESSION', 'SPLASH', 'TIMSTOF')),
        'OTHER_INSTRUMENT = re.compile(r"orbitrap|q.exactive|synapt|tripletof|sciex|ft.icr|impact ii|micrOTOF", re.I)',
        f'SCHEMA = {fields!r}',
        functions(fusion / 'sim_pair_real_blind.py', ('checked', 'file_for')),
        functions(HERE / 'multims2_reference_probe.py', ('emit', 'adduct')),
        functions(HERE / 'mfam_massbank_overlap.py', ('strings', 'first_strings', 'energy')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(Path(__file__), ('author_rows', 'compare', 'compare_row', 'scan_bank', 'run_join')),
        f'run_join({pins!r})',
    )) + '\n'
    compile(program, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=SLUG, title='Enveda 075 mFam baseline overlap', code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], kernel_sources=[CENSUS], dataset_sources=[common['WHEEL'] + '/1', BANK],
                docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=SLUG + '/3', runtime_sha256=sha256(program.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), output=RESULT, pins=pins)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), indent=2))
