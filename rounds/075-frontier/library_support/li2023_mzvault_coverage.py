"""Audit public Li plant standards against the original APEX metadata on offline Kaggle CPU."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import sqlite3
from time import perf_counter

import li2023_mzvault_acquire as acquired
from msnlib_v8_query_coverage import LIBRARIES, digest, exact_overlap, mounted


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
SLUG = 'enveda-075-li2023-plant-mzvault-coverage'
AUTHOR_REF = f'jiyujia/{acquired.SLUG}/1'
ACQUISITION = f'075-li2023-plant-mzvault-assets-2026-11-29.json'
AUTHOR_DB, AUTHOR_SEAL = acquired.DATABASE, acquired.RECEIPT
AUTHOR_BYTES, AUTHOR_SHA = acquired.SIZE, acquired.SHA256
RECORD, PAPER, LICENSE = acquired.RECORD, acquired.PAPER, acquired.LICENSE
RESULT, ROWS = 'li2023_mzvault_coverage.json', 'li2023_mzvault_overlap_rows.json'
MATCH_DA = .02
PROTON, WATER = 1.007276466621, 18.010564684
ION_SHIFTS = {
    '+': {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
          '[M+NH4]+': 18.033823, '[M-H2O+H]+': PROTON - WATER, '[M-2H2O+H]+': PROTON - 2 * WATER},
    '-': {'[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON - WATER,
          '[M+CH2O2-H]-': 46.005479304 - PROTON, '[M+Cl]-': 34.968852682 + .000548580},
}
BANK_COLUMNS = {
    'A': ('normalized_smiles', 'precursor_mz', 'ionization_mode', ('source_library',), None),
    'B': ('smiles', 'precursor_mz', 'ion_mode', ('source', 'source_institution', 'authors'), 'is_casmi_subset'),
}
BANK_COUNTS = {'A': 198_581, 'B': 139_744}
SCOPES = ('stock_metadata', 'filtered_metadata')


def precursor(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) and number > 0 else None


def polarity(value):
    mode = str(value or '').strip().lower()
    if mode in ('+', '+1', 'positive', 'pos', 'p'):
        return '+'
    if mode in ('-', '-1', 'negative', 'neg', 'n'):
        return '-'
    return None


def author_rows(inputs, seal_pin, identity):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    seal_path = mounted(inputs, AUTHOR_REF, AUTHOR_SEAL, seal_pin)
    seal = json.loads(seal_path.read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != 'author_asset_acquisition'
            or seal['benchmark_labels_read'] is not False or seal['competition_submission'] is not False
            or seal['source']['record'] != RECORD or seal['source']['paper'] != PAPER
            or seal['source']['license'] != LICENSE or seal['source']['version'] != 'v1'
            or seal['database']['file'] != AUTHOR_DB or seal['database']['sha256'] != AUTHOR_SHA
            or seal['database']['bytes'] != AUTHOR_BYTES):
        raise ValueError('The author archive provenance or source bytes changed')
    db_path = mounted(inputs, AUTHOR_REF, AUTHOR_DB, AUTHOR_SHA)
    structures, measured, spectra, counts = {}, defaultdict(list), [], Counter()
    with closing(sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        for cid, smi in db.execute('SELECT CompoundId, SmilesDescription FROM CompoundTable ORDER BY CompoundId'):
            counts['compound_rows'] += 1
            smi = (smi or '').strip()
            if not smi:
                counts['compound_without_smiles'] += 1
                continue
            key = identity(smi)
            if key is None:
                counts['compound_smiles_not_metric_identity'] += 1
                continue
            mol = Chem.MolFromSmiles(smi)
            neutral = None
            if len(Chem.GetMolFrags(mol)) == 1 and not Chem.GetFormalCharge(mol):
                neutral = precursor(CalcExactMolWt(mol))
            structures[cid] = (key, smi, neutral)
        for sid, cid, mz, mode, adduct, energy, method, n_mz, n_in in db.execute('''
            SELECT SpectrumId, CompoundId, PrecursorMass, Polarity, PrecursorIonType, CollisionEnergy,
                   FragmentationMode, length(blobMass), length(blobIntensity)
            FROM SpectrumTable ORDER BY SpectrumId
        '''):
            counts['spectrum_rows'] += 1
            mz, mode = precursor(mz), polarity(mode)
            adduct = (adduct or '').strip() or None
            counts['declared_adduct_rows'] += int(adduct is not None)
            if not (mz and mode and n_mz and n_in and n_mz == n_in):
                counts['spectrum_unavailable_in_metadata'] += 1
                continue
            counts['measured_metadata_rows'] += 1
            if cid not in structures:
                counts['measured_without_metric_identity'] += 1
                continue
            key, _, neutral = structures[cid]
            options = []
            if neutral is not None:
                for ad, shift in ION_SHIFTS[mode].items():
                    expected = neutral + shift
                    if expected > 0 and abs(mz - expected) <= max(.003, expected * 1e-5):
                        options.append(dict(adduct=ad, observed_minus_theoretical_da=mz - expected))
            status = ('outside_neutral_scoring_scope' if neutral is None else
                      {0: 'no_mass_compatible_adduct', 1: 'unique_mass_compatible_adduct'}.get(len(options), 'ambiguous'))
            measured[key].append(len(spectra))
            spectra.append(dict(spectrum_id=sid, compound_id=cid, reported_precursor_mz=mz, reported_polarity=mode,
                                reported_adduct=adduct, reported_energy=energy, fragmentation=method,
                                mass_compatibility=status, mass_compatible_adducts=options))
    if (counts['compound_rows'], counts['spectrum_rows'], counts['measured_metadata_rows'],
            counts['declared_adduct_rows']) != (506, 1897, 1896, 0) or not structures or not spectra:
        raise ValueError('The independent SQLite row inventory no longer matches acquisition')
    return seal, structures, measured, spectra, dict(counts)


def bank_rows(parquet, bank):
    name, mass, mode, source, subset = BANK_COLUMNS[bank]
    columns = [name, mass, mode, *source, *([subset] if subset else [])]
    if parquet.metadata.num_rows != BANK_COUNTS[bank] or not set(columns) <= set(parquet.schema_arrow.names):
        raise ValueError(f'The original APEX {bank} spectrum metadata changed')
    unknown = {'', 'none', 'null', 'nan', 'unknown', 'unreported', 'na', 'n/a'}
    for batch in parquet.iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            raw_refs = [str(row[field] or '').strip().lower() for field in source]
            known = [ref for ref in raw_refs if ref not in unknown]
            normalized = (' '.join(known).replace(' ', '').replace('_', '').replace('-', ''))
            if subset and row[subset]:
                eligible = 'casmi_subset_flag'
            elif any(token in normalized for token in ('nist', 'casmi2022', 'casmi22', 'enveda')):
                eligible = 'blocked_source'
            elif not known:
                eligible = 'unknown_source'
            else:
                eligible = 'filtered_in'
            yield row[name], precursor(row[mass]), polarity(row[mode]), eligible


def audit_banks(inputs, targets, spectra, measured, identity):
    import pyarrow.parquet as pq

    structures, banks, files = defaultdict(set), {}, {}
    for bank, spec in zip(('A', 'B'), LIBRARIES, strict=True):
        files[bank] = pq.ParquetFile(mounted(inputs, *spec))
        counts = Counter()
        for literal, mass, mode, scope in bank_rows(files[bank], bank):
            counts[scope] += 1
            counts['reported_positive_precursor'] += mass is not None and mode == '+'
            counts['reported_negative_precursor'] += mass is not None and mode == '-'
            counts['reported_precursor_unknown_polarity'] += mass is not None and mode is None
            if literal:
                structures[literal].add((bank, SCOPES[0], literal))
                if scope == 'filtered_in':
                    structures[literal].add((bank, SCOPES[1], literal))
        banks[bank] = dict(ref=spec[0], file=spec[1], sha256=spec[2], rows=BANK_COUNTS[bank],
                           counts=dict(counts), metadata_columns=list(BANK_COLUMNS[bank][:3]),
                           provenance_columns=list(BANK_COLUMNS[bank][3]))
    reference_rows = ((literal, '', provenance) for literal, provenance in structures.items())
    found, search = exact_overlap(reference_rows, targets, identity, 'Li author structures versus original APEX')
    key_by_literal = {literal: key for key, sources in found.items() for _, _, literal in sources}
    coverage = {key: {(bank, scope) for bank, scope, _ in sources} for key, sources in found.items()}
    by_mz = {key: sorted((spectra[index]['reported_precursor_mz'], index) for index in indexes)
             for key, indexes in measured.items()}
    masses = {key: [mass for mass, _ in rows] for key, rows in by_mz.items()}
    matches = defaultdict(Counter)
    for bank, table in files.items():
        for literal, mz, mode, status in bank_rows(table, bank):
            key = key_by_literal.get(literal)
            if key not in masses or mz is None:
                continue
            low, high = bisect_left(masses[key], mz - MATCH_DA), bisect_right(masses[key], mz + MATCH_DA)
            for other, index in by_mz[key][low:high]:
                if abs(other - mz) > MATCH_DA:
                    continue
                relation = ('unknown_polarity' if mode is None else
                            'same_polarity' if mode == spectra[index]['reported_polarity'] else 'opposite_polarity')
                matches[index][(bank, SCOPES[0], relation)] += 1
                if status == 'filtered_in':
                    matches[index][(bank, SCOPES[1], relation)] += 1
    return coverage, matches, banks, search


def inventory(structures, measured, spectra, coverage, matches):
    details = defaultdict(list)
    for cid, (key, smi, neutral) in structures.items():
        details[key].append(dict(compound_id=cid, smiles=smi, computed_neutral_mass=neutral))
    for key, indexes in measured.items():
        for index in indexes:
            hit = matches.get(index, {})
            spectra[index]['metric_identity'] = key
            spectra[index]['apex_same_identity_precursor'] = [
                dict(bank=bank, scope=scope, polarity_relation=relation, comparator_rows=count)
                for (bank, scope, relation), count in sorted(hit.items())]
    ids = [dict(metric_identity=key, author_compounds=compounds, measured_metadata_rows=len(measured.get(key, ())),
                apex_identity_occurrences=[dict(bank=bank, scope=scope)
                                           for bank, scope in sorted(coverage.get(key, ()))])
           for key, compounds in sorted(details.items())]
    return dict(identities=ids, measured_spectra_with_metric_identity=spectra)


def summarize(targets, measured, spectra, coverage, matches):
    structure = {scope: {} for scope in SCOPES}
    observed = {scope: {} for scope in SCOPES}
    for scope in SCOPES:
        for bank, members in (('A', ('A',)), ('B', ('B',)), ('either', ('A', 'B'))):
            covered = {key for key, occurrences in coverage.items() if any((b, scope) in occurrences for b in members)}
            structure[scope][bank] = dict(identities_in_bank=len(covered), identities_outside_bank=len(targets - covered),
                                          measured_identities_in_bank=len(covered & measured.keys()),
                                          measured_identities_outside_bank=len(measured.keys() - covered))
            hit_rows = defaultdict(set)
            for row, record in matches.items():
                for bank_key, scope_key, relation in record:
                    if scope_key == scope and bank_key in members:
                        hit_rows[relation].add(row)
            any_polarity = set().union(*hit_rows.values())
            same = hit_rows['same_polarity']
            unique = {i for i, row in enumerate(spectra) if len(row['mass_compatible_adducts']) == 1}
            summary = dict(any_reported_precursor_match=len(any_polarity), same_reported_polarity=len(same),
                           unknown_comparator_polarity_without_same_match=len(hit_rows['unknown_polarity'] - same),
                           opposite_polarity_only=len(hit_rows['opposite_polarity'] - same - hit_rows['unknown_polarity']),
                           rows_without_same_reported_polarity=len(spectra) - len(same),
                           rows_without_any_reported_precursor_match=len(spectra) - len(any_polarity),
                           identities_with_same_reported_polarity=len({spectra[i]['metric_identity'] for i in same}),
                           uniquely_mass_compatible_rows_without_same_match=len(unique - same),
                           uniquely_mass_compatible_rows_with_new_identity=sum(
                               spectra[i]['metric_identity'] not in covered for i in unique))
            for mode in ('+', '-'):
                where = {i for i, row in enumerate(spectra) if row['reported_polarity'] == mode}
                summary[mode] = dict(author_rows=len(where), any_reported_precursor_match=len(any_polarity & where),
                                     same_reported_polarity=len(same & where),
                                     uniquely_mass_compatible_rows_without_same_match=len((unique - same) & where))
            observed[scope][bank] = summary
    return structure, observed


def run(inputs, out, seal_pin):
    from rdkit import RDLogger, rdBase

    started = perf_counter()
    RDLogger.DisableLog('rdApp.*')
    identity = identity_function()
    author, structures, measured, spectra, counts = author_rows(inputs, seal_pin, identity)
    targets = {item[0] for item in structures.values()}
    coverage, matches, banks, search = audit_banks(inputs, targets, spectra, measured, identity)
    rows = inventory(structures, measured, spectra, coverage, matches)
    structure, observed = summarize(targets, measured, spectra, coverage, matches)
    unique = [row for row in spectra if len(row['mass_compatible_adducts']) == 1]
    counts.update(metric_identities=len(targets), measured_metric_identities=len(measured),
                  measured_rows_with_metric_identity=len(spectra),
                  measured_rows_by_mass_compatibility=dict(Counter(row['mass_compatibility'] for row in spectra)),
                  unique_mass_compatible_rows=len(unique),
                  unique_mass_compatible_identities=len({row['metric_identity'] for row in unique}),
                  unique_mass_compatible_by_adduct=dict(Counter(row['mass_compatible_adducts'][0]['adduct'] for row in unique)))
    row_file = out / ROWS
    row_file.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='audited', device='CPU', internet=False, competition_submission=False, benchmark_labels_read=False,
                  rdkit=rdBase.rdkitVersion, author_ref=AUTHOR_REF, author_seal_sha256=seal_pin,
                  source=author['source'], database=author['database'], original_apex=banks,
                  counts=counts, exact_structure_scan=search, structure_overlap=structure, precursor_overlap=observed,
                  observed_precursor_window_da=MATCH_DA, plausible_adduct_mass_floor_da=.003,
                  plausible_adduct_mass_ppm=10, candidate_adducts=ION_SHIFTS,
                  polarity_policy='Use reported polarity only. Unknown comparator polarity has no same-polarity credit.',
                  adduct_policy='Mass compatibility is inferred only for a single neutral authored SMILES, among the fixed same-polarity APEX shifts. Author adduct fields are empty.',
                  energy_policy=author['collision_energy_policy'], peaks_decoded=False, near_duplicates_audited=False,
                  scope='Stock metadata records the literal original banks. Filtered metadata excludes unknown provenance, flagged CASMI subset, and explicit NIST, CASMI2022 and Enveda tokens. Coverage is not a spectral match or an evaluation score.',
                  rows_file=ROWS, rows_sha256=digest(row_file), seconds=round(perf_counter() - started, 3))
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='audited', author_identities=len(targets), measured_identities=len(measured),
                          any_stock=structure[SCOPES[0]]['either'], filtered=structure[SCOPES[1]]['either'])), flush=True)


def build(out):
    receipt = json.loads((REFS / ACQUISITION).read_bytes())
    pin = receipt.get('seal_sha256', '')
    if (receipt['status'] != 'VERIFIED' or receipt['ref'] != AUTHOR_REF or not re.fullmatch('[a-f0-9]{64}', pin)
            or receipt['seal']['database']['sha256'] != AUTHOR_SHA):
        raise ValueError('Wait for the exact author archive acquisition on Kaggle')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    identity = run_path(str(HERE.parent / 'virtual_np/c39_request_cache.py'))['identity_function']
    constants = ('LIBRARIES', 'AUTHOR_REF', 'AUTHOR_DB', 'AUTHOR_SEAL', 'AUTHOR_BYTES', 'AUTHOR_SHA', 'RECORD',
                 'PAPER', 'LICENSE', 'RESULT', 'ROWS', 'MATCH_DA', 'ION_SHIFTS', 'BANK_COLUMNS', 'BANK_COUNTS', 'SCOPES')
    runtime = '\n\n'.join((
        'from bisect import bisect_left, bisect_right\nfrom collections import Counter,defaultdict\n'
        'from contextlib import closing\nfrom functools import lru_cache\nfrom hashlib import file_digest\n'
        'import json,sqlite3,subprocess,sys\nfrom math import isfinite\nfrom pathlib import Path\nfrom time import perf_counter\n'
        'inputs = Path("/kaggle/input")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        *(getsource(fn) for fn in (digest, mounted, identity, exact_overlap, precursor, polarity, author_rows,
                                   bank_rows, audit_banks, inventory, summarize, run)),
        f'run(inputs, Path("/kaggle/working"), {pin!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    datasets = [common['WHEEL'] + '/1', *(spec[0] for spec in LIBRARIES)]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], dataset_sources=datasets,
                kernel_sources=[AUTHOR_REF], docker_image=common['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], datasets=datasets, outputs=[RESULT, ROWS],
                author_seal_sha256=pin, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
