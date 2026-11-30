"""Package the author MultiMS2 release and probe independent MassBank110 spectral coverage."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest, md5, sha256
from io import BytesIO, StringIO
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-multims2'
URL = 'https://zenodo.org/records/17417089/files/zamboni-lab/MultiMS2-0.0.1.zip?download=1'
AUTHOR_MD5 = 'fd68056c580e672438e5cb83d6dc3bed'
ARCHIVE_BYTES = 23821215
SOURCE_ROWS = 43728
SEAL = 'multims2_source_seal.json'
CID_ROWS = 'multims2_cid.jsonl.gz'
RESULT = 'multims2_mb110_coverage.json'
APEX = ('taeyangg4/casmi26-extlib-gnps-full/1', 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1')
COMP = 'enveda-casmi26-molecule-id-mass-spectra'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
MATCH_SCORE = .90
MATCH_PEAKS = 6


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def emit(path, obj):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def mgf_blocks(stream):
    fields = fragments = None
    for raw in stream:
        line = raw.decode('utf-8').strip()
        if not line or line.startswith(('#', ';', '!')):
            continue
        if line == 'BEGIN IONS' and fields is None:
            fields, fragments = {}, []
        elif line == 'END IONS' and fields is not None:
            yield fields, fragments
            fields = fragments = None
        elif fields is None or line in ('BEGIN IONS', 'END IONS'):
            raise ValueError('Unexpected author MGF block boundary')
        elif '=' in line and not fragments:
            key, value = line.split('=', 1)
            if key in fields:
                raise ValueError(f'Repeated author MGF field {key}')
            fields[key] = value
        else:
            mz, intensity = map(float, line.split()[:2])
            if not isfinite(mz) or not isfinite(intensity):
                raise ValueError('Non-finite author MGF fragment')
            fragments.append((mz, intensity))
    if fields is not None:
        raise ValueError('Incomplete author MGF block')


def acquire():
    with urlopen(Request(URL, headers={'User-Agent': 'MultiMS2 reproducibility audit'}), timeout=90) as response:
        raw = response.read(ARCHIVE_BYTES + 1)
    if len(raw) != ARCHIVE_BYTES or md5(raw, usedforsecurity=False).hexdigest() != AUTHOR_MD5:
        raise ValueError('Zenodo source differs from the author version and published checksum')
    fields_seen, modes, modalities, adducts, energies, stats = (Counter() for _ in range(6))
    out_file = out / CID_ROWS
    with ZipFile(BytesIO(raw)) as archive:
        member, = [item for item in archive.infolist() if item.filename.endswith('/data/multims2_spectra.mgf')]
        if not 100_000 < member.file_size < 400_000_000:
            raise ValueError('Unexpected uncompressed author MGF length')
        with archive.open(member) as stream:
            mgf_sha = file_digest(stream, 'sha256').hexdigest()
        with (archive.open(member) as stream, out_file.open('wb') as dest,
              gzip.GzipFile(fileobj=dest, filename='', mode='wb', mtime=0) as gz):
            for ordinal, (fields, fragments) in enumerate(mgf_blocks(stream), 1):
                fields_seen.update(fields.keys())
                modality = fields.get('FRAGMENTATION_METHOD', '').upper()
                modalities[modality] += 1
                if modality != 'CID':
                    continue
                add = fields.get('ADDUCT', '')
                modes[fields.get('IONMODE', '')] += 1
                adducts[add] += 1
                energies[fields.get('COLLISION_ENERGY', '')] += 1
                if not (fragments and all(fields.get(key) for key in ('SMILES', 'ADDUCT', 'PRECURSOR_MZ', 'FEATURE_ID'))
                        and (fields.get('SOURCE_SCAN_USI') or fields.get('FILENAME'))):
                    stats['incomplete_cid'] += 1
                    continue
                row = dict(accession=f"{fields['FEATURE_ID']}/{ordinal}", smiles=fields['SMILES'], adduct=add,
                           precursor=fields['PRECURSOR_MZ'], mode=fields.get('IONMODE'),
                           source_usi=fields.get('SOURCE_SCAN_USI'), source_file=fields.get('FILENAME'),
                           collection=fields.get('DESCRIPTION'), dataset=fields.get('DATASET_ID'),
                           energy=fields.get('COLLISION_ENERGY'), peaks=fragments)
                gz.write((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode())
                stats['sealed_cid'] += 1
    if sum(modalities.values()) != SOURCE_ROWS or not all(modalities[name] for name in ('CID', 'EAD')) or not stats['sealed_cid']:
        raise ValueError(f'Unexpected author modality roster {dict(modalities)}')
    report = dict(status='sealed', doi='10.5281/zenodo.17417089', data_license='CC0-1.0',
                  archive_bytes=len(raw), author_md5=AUTHOR_MD5, archive_sha256=sha256(raw).hexdigest(),
                  member=member.filename, member_bytes=member.file_size, member_sha256=mgf_sha,
                  modalities=modalities, cid_modes=modes, cid_adducts=adducts, cid_energies=energies,
                  fields=fields_seen, cid_records=stats['sealed_cid'], incomplete_cid=stats['incomplete_cid'],
                  cid_sha256=digest(out_file))
    print(json.dumps(dict(source_seal_sha256=emit(out / SEAL, report), report=report)), flush=True)


def spectrum(mz, intensity, precursor):
    spec = normalize(mz, intensity)
    if spec is None:
        return None
    m, y = spec
    use = (m < precursor - .5) & (y >= .005)
    if use.sum() < MATCH_PEAKS:
        return None
    m, y = m[use], y[use]
    return (m, np.sqrt(y / y.sum())), near_peaks(*spec, precursor)


def mass_match(left, right):
    return abs(left - right) <= .002 + max(left, right) * 1e-5


def adduct(value):
    value = re.sub(r'\s+', '', str(value or ''))
    return {'[M+H-H2O]+': '[M-H2O+H]+', '[M-H2O-H]-': '[M-H-H2O]-'}.get(value, value)


def query_spectra(query_path):
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(BytesIO(checked(query_path, QUERIES_PIN)), columns=list(columns)).to_pylist()
    if len(rows) != 170 or len({row['spectrum_id'] for row in rows}) != 170 or len({row['molecule_id'] for row in rows}) != CASES:
        raise ValueError('Unexpected original independent query roster')
    grouped = {row['molecule_id']: [] for row in rows}
    for row in rows:
        add, mass = adduct(row['adduct']), row['precursor_mz']
        if add in ADD and mass is not None and isfinite(mass) and mass > 0:
            spec = spectrum(row['ms2_mzs'], row['ms2_normalized_intensities'], mass)
            grouped[row['molecule_id']].append((add, mass, spec))
    return grouped


def reference_rows(source, identify):
    for line in source:
        row = json.loads(line)
        add = adduct(row['adduct'])
        if add not in ADD:
            continue
        mass = float(row['precursor'].split()[0])
        if not isfinite(mass) or mass <= 0 or '.' in row['smiles']:
            continue
        yield row, add, mass, identify(row['smiles'])


def candidates(source, grouped, identify):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    queries = defaultdict(list)
    for mid, scans in grouped.items():
        for add, mass, spec in scans:
            queries[add].append((mid, mass, spec))
    precursor_keys = defaultdict(set)
    scored = defaultdict(list)
    qualified_rows = {}
    stats = Counter()
    for row, add, mass, key in reference_rows(source, identify):
        if key is None:
            continue
        compare = [(mid, spec) for mid, q_mz, spec in queries[add] if mass_match(mass, q_mz)]
        if not compare:
            continue
        mol = Chem.MolFromSmiles(row['smiles'])
        if mol is None or not mass_match(mass, CalcExactMolWt(mol) + ADD[add]):
            stats['outside_theoretical_mass'] += 1
            continue
        stats['same_adduct_and_measured_mass'] += 1
        for mid, _ in compare:
            precursor_keys[mid].add(identity_key(key))
        spec = spectrum(*zip(*row['peaks']), mass)
        if spec is None:
            continue
        if any(q and near_duplicate(q[1], spec[1]) for _, q in compare):
            stats['near_copies_of_panel_spectrum_removed'] += 1
            continue
        for mid, q in compare:
            if q is None:
                continue
            similarity, peaks_matched = dot(q[0], spec[0])
            if similarity >= MATCH_SCORE and peaks_matched >= MATCH_PEAKS:
                accession = row['accession']
                scored[mid].append((identity_key(key), similarity, peaks_matched, accession))
                qualified_rows[accession] = dict(row, key=key, adduct=add, observed_mz=mass,
                                                 raw_key=Chem.MolToInchiKey(mol)[:14], core=spec[1])
    return precursor_keys, scored, qualified_rows, stats


def previous_refs(new_rows, identify):
    a_meta, b_meta = (file_for(inputs, ref, name) for ref, name in zip(APEX, ('ext_meta.parquet', 'spectra.parquet')))
    a_mz, a_y = (file_for(inputs, APEX[0], name) for name in ('ext_mz.npy', 'ext_in.npy'))
    paths = [a_meta, a_mz, a_y, b_meta]
    for path in paths:
        if digest(path) != APEX_PINS[path.name]:
            raise ValueError(f'Changed reference asset {path.name}')
    by_key = defaultdict(list)
    for row in new_rows.values():
        by_key[row['key']].append(row)
    present, copies = defaultdict(set), defaultdict(set)

    def compare(bank, source, smiles, add, mass, mz, intensity):
        if mass is None or not isfinite(mass) or 'nist' in source.lower():
            return
        key = identify(smiles)
        interested = [row for row in by_key[key] if row['adduct'] == adduct(add)
                      and mass_match(row['observed_mz'], mass)] if key in by_key else []
        if not interested:
            return
        spec = normalize(mz, intensity)
        if spec is None:
            return
        core = near_peaks(*spec, mass)
        for row in interested:
            present[row['accession']].add(bank)
            if near_duplicate(row['core'], core):
                copies[row['accession']].add(bank)

    a = pq.read_table(a_meta, columns=['source_library', 'normalized_smiles', 'adduct', 'precursor_mz']).to_pylist()
    a_named = Counter(row['source_library'] for row in a if 'multims2' in str(row['source_library']).lower())
    if new_rows:
        masses = np.sort([row['observed_mz'] for row in new_rows.values()])
        low, high = float(masses[0]), float(masses[-1])
        window = .002 + high * 1e-5
        mz = np.load(a_mz, mmap_mode='r')
        intensities = np.load(a_y, mmap_mode='r')
        if mz.shape != intensities.shape or mz.shape != (len(a), 128):
            raise ValueError('APEX A arrays and metadata differ')
        for i, row in enumerate(a):
            p = row['precursor_mz']
            if p is not None and np.searchsorted(masses, p + window, 'right') > np.searchsorted(masses, p - window):
                compare('APEX_A', str(row['source_library']), row['normalized_smiles'], row['adduct'],
                        p, mz[i], np.square(intensities[i]))
        b_columns = ['source', 'smiles', 'adduct', 'precursor_mz', 'mzs', 'intensities', 'is_casmi_subset']
        for row in pq.read_table(b_meta, columns=b_columns, filters=[
                ('precursor_mz', '>=', low - window), ('precursor_mz', '<=', high + window)]).to_pylist():
            p = row['precursor_mz']
            if not row['is_casmi_subset'] and np.searchsorted(masses, p + window, 'right') > np.searchsorted(masses, p - window):
                compare('APEX_B', str(row['source']), row['smiles'], row['adduct'], p, row['mzs'], row['intensities'])
        train = file_for(inputs, 'kaggle/' + COMP, 'train.parquet')
        if digest(train) != TRAIN_PIN:
            raise ValueError('Changed official training input')
        keys = sorted({key for row in new_rows.values() for key in (row['raw_key'], row['key'][0]) if key})
        t_fields = ['ingest_lib', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
        for row in pq.read_table(train, columns=t_fields, filters=[('inchikey14', 'in', keys)]).to_pylist():
            compare('official_train', str(row['ingest_lib']), row['normalized_smiles'], row['adduct'],
                    row['precursor_mz'], row['ms2_mzs'], row['ms2_normalized_intensities'])
    return present, copies, a_named


def ranked(scored, include):
    best = {}
    for key, score, n, accession in scored:
        if include(accession):
            best[key] = max(best.get(key, (0., 0)), (score, n))
    return sorted(best, key=lambda key: (-best[key][0], -best[key][1], key))


def cover(source_pin, source_ref):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, source_ref, SEAL)
    seal = json.loads(checked(path, source_pin))
    cid = path.with_name(CID_ROWS)
    if (seal['status'] != 'sealed' or seal['author_md5'] != AUTHOR_MD5
            or sum(seal['modalities'].values()) != SOURCE_ROWS or digest(cid) != seal['cid_sha256']):
        raise ValueError('Source output differs from the completed public archive seal')
    label_folder = file_for(inputs, LABEL_REF, 'pipeline_queries.parquet').parent
    queries = query_spectra(label_folder / 'pipeline_queries.parquet')
    identify = identity_function()
    with gzip.open(cid, 'rt', encoding='utf-8') as stream:
        precursor_keys, scored, qualified, search_counts = candidates(stream, queries, identify)
    present, copies, source_in_apex = previous_refs(qualified, identify)
    tiers = {'all_independent': lambda ref: True,
             'no_apex_near_copy': lambda ref: not (copies[ref] & {'APEX_A', 'APEX_B'}),
             'no_reference_near_copy': lambda ref: not copies[ref],
             'new_adduct_mass_identity': lambda ref: not present[ref]}
    ranks = {tier: {mid: ranked(scored[mid], include) for mid in queries} for tier, include in tiers.items()}
    truths, _ = grade_truths(inputs)
    panels = {'all': Counter(), 'outside_original_top25': Counter(), 'not_original_first': Counter()}
    for mid, (key, stock, _) in truths.items():
        stock_rank = stock.index(key.hex()) + 1 if key.hex() in stock else 0
        selected = [panels['all']]
        if not stock_rank:
            selected.append(panels['outside_original_top25'])
        if stock_rank != 1:
            selected.append(panels['not_original_first'])
        for panel in selected:
            panel['cases'] += 1
            panel['stock_rank1'] += stock_rank == 1
            panel['stock_top25'] += stock_rank > 0
            panel['truth_same_measured_mass_adduct'] += key in precursor_keys[mid]
            for tier, rank in ranks.items():
                order = rank[mid]
                panel[f'{tier}_rank1'] += bool(order and order[0] == key)
                panel[f'{tier}_top25'] += key in order[:25]
                panel[f'{tier}_anywhere'] += key in order
                panel[f'{tier}_wrong_rank1'] += bool(order and order[0] != key)
    if (panels['all']['cases'], panels['all']['stock_rank1'], panels['outside_original_top25']['cases']) != (110, 29, 57):
        raise ValueError('Wrong original terminal control')
    report = dict(status='measured_coverage', release=source_ref, source_seal_sha256=source_pin,
                  stock_ref=BASE_REF, stock_sha256=BASE_STOCK_PIN, query_sha256=QUERIES_PIN, source_audit_sha256=APEX_PINS,
                  training_sha256=TRAIN_PIN, official_train_filter='measured-support author raw/metric InChIKey14',
                  labels_read_after_orders=True, new_model_requests=0, competition_submission=False,
                  mass_tolerance='10 ppm + 0.002 Da', min_matched_fragments=MATCH_PEAKS, min_cosine=MATCH_SCORE,
                  apex_multims2_named_rows=source_in_apex, queries_with_usable_spectra=sum(any(q[2] for q in s) for s in queries.values()),
                  spectral_matches=len(qualified), historical_same_identity=Counter(bank for ref in qualified for bank in present[ref]),
                  historical_peak_copies=Counter(bank for ref in qualified for bank in copies[ref]),
                  search_counts=search_counts, panels=panels)
    print(json.dumps(dict(report_sha256=emit(out / RESULT, report), report=report)), flush=True)


def declared(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Missing {name} constant in {path.name}')


def build(stage, out, source_pin, source_ref):
    fusion = HERE.parent / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('AUTHOR_MD5', 'URL', 'ARCHIVE_BYTES', 'SOURCE_ROWS', 'SEAL', 'CID_ROWS')}
    prelude = """from collections import Counter, defaultdict
import csv, gzip, json, re, subprocess, sys
from hashlib import file_digest, md5, sha256
from io import BytesIO, StringIO
from math import isfinite
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
inputs = Path('/kaggle/input')
out = Path('/kaggle/working')"""
    imports = helpers = ''
    datasets, mounts, competitions = [], [], []
    if stage == 'source':
        names = ('digest', 'emit', 'mgf_blocks', 'acquire')
        entry, outputs = 'acquire()', [SEAL, CID_ROWS]
    else:
        if not re.fullmatch('[0-9a-f]{64}', source_pin or '') or not re.fullmatch(
                f'{OWNER}/{SLUG}-source/[1-9][0-9]*', source_ref or ''):
            raise ValueError('Coverage requires a completed same-account public source seal and version')
        sys.path.insert(0, str(fusion))
        baseline = run_path(str(fusion / 'mb110_v80_deep_c34_score.py'))
        constants.update({name: baseline[name] for name in ('BASE_REF', 'BASE_STOCK_PIN', 'LABEL_REF', 'LABEL_PIN',
                                                           'QUERIES_PIN', 'CASES', 'SOURCES')})
        constants.update({name: globals()[name] for name in ('RESULT', 'APEX', 'COMP', 'TRAIN_PIN', 'MATCH_SCORE', 'MATCH_PEAKS')})
        constants.update(CONTROL=baseline['frozen_control'](), ADD=declared(HERE / 'audit.py', 'ADD'),
                         APEX_PINS=declared(HERE / 'zenotof_apex.py', 'PINS'))
        helpers = '\n\n'.join((
            functions(fusion / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
            functions(fusion / 'mb110_maxsim_deep_recall.py', ('identity_key',)),
            functions(fusion / 'mb110_maxsim_deep_grade.py', ('grade_truths',)),
            functions(fusion / 'mb110_v80_deep_c34_score.py', ('label_data',)),
            functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
            functions(HERE.parent / 'library_support/run.py', ('dot',)),
        ))
        imports = common['METRIC_BOOTSTRAP'] + '\nimport numpy as np\nimport pyarrow.parquet as pq\nfrom functools import lru_cache'
        names = ('digest', 'emit', 'spectrum', 'mass_match', 'adduct', 'query_spectra', 'reference_rows',
                 'candidates', 'previous_refs', 'ranked', 'cover')
        entry, outputs = f'cover({source_pin!r}, {source_ref!r})', [RESULT]
        datasets = [common['WHEEL'] + '/1', *APEX]
        mounts = [source_ref, baseline['BASE_REF'], baseline['LABEL_REF']]
        competitions = [COMP]
    declarations = '\n'.join(f'{name} = {value!r}' for name, value in constants.items())
    program = '\n\n'.join((prelude, declarations, imports, helpers, functions(Path(__file__), names), entry)) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(program, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=stage == 'source',
                competition_sources=competitions, kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(status='PACKAGED', slot='CPU', **meta, outputs=outputs, runtime_sha256=sha256(program.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('source', 'coverage'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-pin')
    parser.add_argument('--source-ref', default=f'{OWNER}/{SLUG}-source/1')
    print(json.dumps(build(**vars(parser.parse_args()))))
