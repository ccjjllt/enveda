"""Verify the MassKG author-measured standards on Kaggle."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, md5, sha256
from inspect import getsource
from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from runpy import run_path
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
FETCH = 'enveda-075-masskg-author-standards'
AUDIT = 'enveda-075-masskg-standard-census'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
ARTICLE = 'https://doi.org/10.1016/j.csbj.2024.09.001'
DS = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC11415640.1/'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
ASSETS = {
    'mmc3.zip': (54_895, '756f7c900305906a1ce47707057b5f64'),
    'mmc4.zip': (54_592, 'b16f83777b7b43a89253079c0899a247'),
    'mmc5.xlsx': (452_747, '15a87e437176b827fddb5c903e14e033'),
}
AUTHOR_RECEIPT = 'masskg_author_standards.json'
RESULT = 'masskg_standard_census.json'
MEMBERS = {'positive': ('mmc3.zip', 'Supplementary File 3.msp', 314),
           'negative': ('mmc4.zip', 'Supplementary File 4.msp', 320)}
KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]')
NUMBER = re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')
IONS = {'[M+H]+': 1.0072764666, '[M+Na]+': 22.9892207, '[M+K]+': 38.9631579, '[M-H]-': -1.0072764666,
        '[M+NH4]+': 18.0338256, '[M+Cl]-': 34.9694013, '[M+FA-H]-': 44.9982029}
COPY_TYPES = ('exact_normalized', 'precision_match', 'projected_copy', 'near_duplicate')


def download(asset, size, checksum):
    url = DS + asset
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'MassKG author standards audit'})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=25) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError('Unexpected publisher transport')
                data = response.read(size + 1)
            break
        except (OSError, URLError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)
    if len(data) != size or md5(data, usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f'Publisher bytes changed for {asset}')
    return data


def named_members(data):
    with ZipFile(BytesIO(data)) as archive:
        result = {}
        members = archive.infolist()
        if len(members) > 30 or sum(m.file_size for m in members) > 6 << 20:
            raise ValueError('Unexpected size of the publisher archive members')
        for item in members:
            path = PurePosixPath(item.filename)
            if item.is_dir() or '__MACOSX' in path.parts or path.name.startswith('.'):
                continue
            if path.is_absolute() or '..' in path.parts or item.filename in result:
                raise ValueError('Unexpected path in the publisher archive')
            member = archive.read(item)
            result[item.filename] = dict(bytes=len(member), sha256=sha256(member).hexdigest())
        return result


def emit(path, value):
    content = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(content)
    return sha256(content).hexdigest()


def fetch(out):
    if any(Path('/kaggle/input').glob('*')):
        raise ValueError('Publisher acquisition expects no mounted inputs')
    results = {}
    for file, (size, checksum) in ASSETS.items():
        raw = download(file, size, checksum)
        results[file] = dict(bytes=size, md5=checksum, sha256=sha256(raw).hexdigest())
        if file.endswith('.zip'):
            results[file]['members'] = named_members(raw)
        (out / file).write_bytes(raw)
    report = dict(status='verified_masskg_author_standards', article=ARTICLE, pmc_prefix=DS, license=LICENSE,
                  role='Author in-house measured test standards, supplementary files 3, 4 and 5',
                  publisher_version='PMC11415640.1', files=results,
                  competition_inputs_read=False, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / AUTHOR_RECEIPT, report), files=results)), flush=True)


def key_name(value):
    return re.sub(r'[^a-z0-9]', '', str(value).casefold()) if value is not None else ''


def label_value(fields, *aliases):
    return next((fields[name] for name in aliases if fields.get(name)), '')


def read_msp(raw):
    values, peaks = {}, []
    for line in (*raw.decode('utf-8-sig').splitlines(), ''):
        line = line.strip()
        if not line:
            if values:
                yield values, peaks
                values, peaks = {}, []
            continue
        if line.startswith(('#', '//')):
            continue
        name, sep, value = line.partition(':')
        field = key_name(name)
        if sep and re.match(r'[a-zA-Z]', name):
            if field == 'name' and values:
                yield values, peaks
                values, peaks = {}, []
            values[field] = value.strip()
            continue
        for entry in line.split(';'):
            pair = entry.strip().split()
            if len(pair) >= 2 and all(NUMBER.fullmatch(item) for item in pair[:2]):
                mass, intensity = map(float, pair[:2])
                if isfinite(mass) and isfinite(intensity) and mass > 0 and intensity >= 0:
                    peaks.append((mass, intensity))


def structures(path, identify):
    from openpyxl import load_workbook
    from rdkit import Chem

    workbook = load_workbook(path, read_only=True, data_only=True)
    candidate_names = {'name', 'compoundname', 'nameenglish', 'englishname', 'compound', 'compoundid', 'cpdname',
                       'metabolite', 'metabolitename', 'compoundnames', 'synonyms', 'trivialname'}
    names, direct, summaries = defaultdict(set), {}, {}
    for sheet in workbook:
        header = None
        for row in sheet.values:
            if header is None:
                letters = [key_name(value) for value in row]
                if any('smiles' in v or 'inchikey' in v or v in candidate_names for v in letters):
                    header = letters
                    summaries[sheet.title] = dict(columns=header, nonempty_rows=0, linked_identities=0)
                continue
            if not any(value is not None for value in row):
                continue
            summaries[sheet.title]['nonempty_rows'] += 1
            text = {key: value.strip() for key, value in zip(header, row) if key and isinstance(value, str) and value.strip()}
            literal = next((v for k, v in text.items() if 'smiles' in k), '')
            inchikey = next((v for k, v in text.items() if 'inchikey' in k), '')
            mol = Chem.MolFromSmiles(literal) if literal else None
            if mol is None:
                inchi = next((v for k, v in text.items() if 'inchi' in k and v.startswith('InChI=')), '')
                mol = Chem.MolFromInchi(inchi) if inchi else None
                literal = Chem.MolToSmiles(mol) if mol else ''
            if mol is None or not (identity := identify(literal)):
                continue
            computed = Chem.MolToInchiKey(mol)[:14]
            if KEY.fullmatch(inchikey) and inchikey[:14] != computed:
                continue
            if computed in direct and direct[computed] != identity:
                raise ValueError('Conflicting author workbook identities for one raw connectivity')
            direct[computed] = identity
            for name in (value for col, value in text.items() if col in candidate_names):
                names[key_name(name)].add(computed)
            summaries[sheet.title]['linked_identities'] += 1
    workbook.close()
    return direct, names, summaries


def author_spectra(folder, seal, identify):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    indexed, names, workbook = structures(folder / 'mmc5.xlsx', identify)
    out, all_stats = [], {}
    for polarity, (archive, member, expected) in MEMBERS.items():
        with ZipFile(folder / archive) as source:
            raw = source.read(member)
        match = seal['files'][archive]['members'][member]
        if (len(raw), sha256(raw).hexdigest()) != (match['bytes'], match['sha256']):
            raise ValueError('Author member changed after public acquisition')
        counts, field_counts, ion_counts = Counter(), Counter(), Counter()
        for fields, peaklist in read_msp(raw):
            declared = label_value(fields, 'numpeaks', 'numberofpeaks')
            if not declared and not peaklist:
                counts['metadata_only_blocks'] += 1
                continue
            counts['records'] += 1
            field_counts.update(fields.keys())
            ion = label_value(fields, 'precursortype', 'adduct', 'ion', 'iontype')
            ion = re.sub(r'\s+', '', ion).replace(']1+', ']+').replace(']1-', ']-')
            ion_counts[ion or 'missing'] += 1
            counts['reported_adduct'] += bool(ion)
            counts['reported_collision_energy'] += bool(label_value(fields, 'collisionenergy', 'collisionenergies', 'ce'))
            counts['reported_raw_file_or_scan'] += bool(label_value(fields, 'rawfile', 'spectrumid', 'scanid', 'filename', 'usi'))
            counts['reported_instrument'] += bool(label_value(fields, 'instrument', 'instrumenttype', 'massspectrometer'))
            key = KEY.search(label_value(fields, 'inchikey', 'inchikey2d') or fields.get('comment', ''))
            raw_key = key.group(0)[:14] if key else ''
            literal = label_value(fields, 'smiles', 'canonicalsmiles', 'isomericsmiles')
            mol = Chem.MolFromSmiles(literal) if literal else None
            if mol is None:
                inchi = fields.get('inchi', '')
                mol = Chem.MolFromInchi(inchi) if inchi.startswith('InChI=') else None
                literal = Chem.MolToSmiles(mol) if mol else ''
            identity = identify(literal) if mol else None
            if identity is not None:
                computed = Chem.MolToInchiKey(mol)[:14]
                if raw_key and computed != raw_key:
                    counts['conflicting_embedded_keys'] += 1
                    raw_key, identity = '', None
                else:
                    raw_key = computed
                    counts['embedded_identity'] += 1
            named_keys = names.get(key_name(fields.get('name')))
            if not raw_key and named_keys and len(named_keys) == 1:
                raw_key, = named_keys
                counts['workbook_name_link'] += 1
            if identity is None and raw_key in indexed:
                identity = indexed[raw_key]
                counts['workbook_identity_link'] += 1
            if identity is not None and raw_key in indexed and identity != indexed[raw_key]:
                counts['conflicting_workbook_identity'] += 1
                raw_key, identity = '', None
            precursor_str = label_value(fields, 'precursormz', 'precursormass', 'parentmz', 'pepmass', 'mz')
            match = NUMBER.search(precursor_str)
            precursor = float(match.group(0)) if match else 0.
            counts['reported_precursor'] += bool(precursor > 0)
            counts['structure_resolved'] += bool(identity)
            counts['valid_raw_key'] += bool(raw_key)
            cardinality_matches = declared == str(len(peaklist))
            good = len(peaklist) >= 4 and cardinality_matches
            counts['peak_rows'] += len(peaklist)
            counts['matching_peak_count'] += cardinality_matches
            counts['at_least_four_declared_peaks'] += good
            counts['embedded_precursor_in_10ppm'] += bool(mol and precursor > 0 and ion in IONS and
                abs(ExactMolWt(mol) + IONS[ion] - precursor) <= max(.001, precursor * 1e-5))
            pair = normalize(*zip(*peaklist, strict=True)) if good else None
            if pair is not None and precursor > 0 and (raw_key or identity):
                counts['usable_indexed_peak_spectra'] += 1
                out.append(dict(polarity=polarity, raw=raw_key, identity=identity, precursor=precursor,
                                adduct=ion, pair=pair, near={'measured': near_peaks(*pair, precursor)}))
        if counts['records'] != expected:
            raise ValueError(f'{polarity} publisher MSP census changed: {dict(counts)}')
        all_stats[polarity] = dict(counts=dict(counts), fields=dict(field_counts), adducts=dict(ion_counts))
    return out, indexed, workbook, all_stats


def train_copies(train, source, identify):
    import pyarrow as pa
    import pyarrow.parquet as pq

    train = pq.ParquetFile(train)
    ordered = sorted(enumerate(source), key=lambda item: item[1]['precursor'])
    masses = np.array([item['precursor'] for _, item in ordered])
    raw_set = {item['raw'] for item in source if item['raw']}
    metric_set = {item['identity'] for item in source if item['identity']}
    compare_fields = ['inchikey14', 'normalized_smiles', 'ingest_lib', 'adduct', 'precursor_mz']
    peak_fields = ['ms2_mzs', 'ms2_normalized_intensities']
    counts, results = Counter(), defaultdict(set)
    for group in range(train.num_row_groups):
        rows = train.read_row_group(group, columns=compare_fields)
        mz = rows['precursor_mz'].to_numpy()
        width = np.maximum(.005, mz * 1e-5)
        lo, hi = np.searchsorted(masses, mz - width), np.searchsorted(masses, mz + width, side='right')
        relevant = np.flatnonzero(lo < hi)
        mapping = {}
        for i, row in zip(relevant, rows.take(pa.array(relevant)).to_pylist(), strict=True):
            context = ordered[lo[i]:hi[i]]
            literal = row['normalized_smiles']
            eligible = []
            for index, item in context:
                adduct = re.sub(r'\s+', '', str(row['adduct'] or '')).replace(']1+', ']+').replace(']1-', ']-')
                if item['adduct'] and adduct != item['adduct']:
                    continue
                raw_match = item['raw'] and item['raw'] in raw_set and row['inchikey14'] == item['raw']
                metric_match = item['identity'] in metric_set and identify(literal) == item['identity'] if not raw_match and literal else False
                if raw_match or metric_match:
                    eligible.append((index, item))
            if eligible:
                mapping[int(i)] = (row['ingest_lib'], float(mz[i]), eligible)
        if not mapping:
            continue
        counts['candidate_train_rows'] += len(mapping)
        offsets = np.fromiter(mapping, dtype=np.int64)
        begin = 0
        for batch in train.iter_batches(row_groups=[group], columns=peak_fields, batch_size=8192):
            end = begin + len(batch)
            selected = offsets[np.searchsorted(offsets, begin):np.searchsorted(offsets, end)]
            data = batch.take(pa.array(selected - begin)).to_pylist() if len(selected) else ()
            for offset, row in zip(selected, data, strict=True):
                library, precursor, refs = mapping[int(offset)]
                train_peaks = normalize(row[peak_fields[0]], row[peak_fields[1]])
                for index, item in refs:
                    category = match_type(item, train_peaks, 'measured', precursor)
                    counts[category] += 1
                    if category in COPY_TYPES:
                        results[index].add((str(library), category))
            if end > offsets[-1]:
                break
            begin = end
        if end <= offsets[-1]:
            raise ValueError('Incomplete training peak projection')
    return dict(results), dict(counts)


def audit(inputs, out, seal_pin):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    paths = [item for item in inputs.rglob(AUTHOR_RECEIPT) if FETCH in item.parts]
    if len(paths) != 1 or sha256(paths[0].read_bytes()).hexdigest() != seal_pin:
        raise ValueError('Expected the exact publisher receipt before offline processing')
    folder = paths[0].parent
    sealed = json.loads(paths[0].read_bytes())
    if (sealed['status'], sealed['article'], sealed['license'], sealed['competition_submission']) != (
            'verified_masskg_author_standards', ARTICLE, LICENSE, False):
        raise ValueError('Unexpected publisher receipt scope')
    for name, (size, checksum) in ASSETS.items():
        data, known = (folder / name).read_bytes(), sealed['files'][name]
        if (len(data), md5(data, usedforsecurity=False).hexdigest(), sha256(data).hexdigest()) != (size, checksum, known['sha256']):
            raise ValueError('Verified publisher asset changed')
    identify = identity_function()
    source, structures_index, workbook, stats = author_spectra(folder, sealed, identify)
    print(json.dumps(dict(author_schema=stats, workbook=workbook, workbook_raw_keys=len(structures_index))), flush=True)
    train = verified_train(inputs)
    raw = {ref['raw'] for ref in source if ref['raw']} | set(structures_index)
    metric = {ref['identity'] for ref in source if ref['identity']} | set(structures_index.values())
    raw_hits, metric_hits, unresolved, train_stats = train_exposure(train, raw, metric, identify)
    copies, comparisons = train_copies(train, source, identify)
    groups = {}
    for name in MEMBERS:
        selected = [(index, item) for index, item in enumerate(source) if item['polarity'] == name]
        confirmed = [(index, item) for index, item in selected if item['raw'] and item['identity']]
        unseen = [(index, item) for index, item in confirmed if item['raw'] not in raw_hits and
                  item['identity'] not in metric_hits and item['identity'][1] not in unresolved]
        groups[name] = dict(usable_spectra=len(selected), usable_resolved_identities=len({x['identity'] for _, x in confirmed}),
                            same_raw_key_spectra=sum(x['raw'] in raw_hits for _, x in selected),
                            same_metric_identity_spectra=sum(x['identity'] in metric_hits for _, x in selected),
                            no_observed_train_identity_spectra=len(unseen),
                            no_observed_train_identities=len({x['identity'] for _, x in unseen}),
                            detected_train_copy_spectra=sum(index in copies for index, _ in selected),
                            copy_sources=dict(Counter(tag for index, _ in selected if index in copies for tag in
                                                      {f'{lib}:{category}' for lib, category in copies[index]})))
    report = dict(status='verified_masskg_offline_census', source_ref=f'{OWNER}/{FETCH}/1', author_seal_sha256=seal_pin,
                  article=ARTICLE, license=LICENSE, author_spectra=stats, workbook_schema=workbook,
                  workbook_raw_keys=len(structures_index), author_expected_structures=257, rdkit=rdBase.rdkitVersion,
                  train_sha256=TRAIN_SHA, train_metadata=train_stats, train_peak_comparisons=comparisons, groups=groups,
                  competition_test_or_benchmark_labels_read=False, competition_submission=False,
                  scope='Observed official-train identity and conservative same-precursor peak agreement. Missing raw arrays, '
                        'no detected copy and different peaks do not prove an independent original vendor frame.')
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report), groups=groups)), flush=True)


def build(out, phase, seal_pin=None, version=1):
    if version != 1 and phase != 'audit':
        raise ValueError('Only the offline census has a replacement version')
    out.mkdir(parents=True, exist_ok=False)
    head = Path(__file__).read_text().split('\ndef build(', 1)[0]
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if phase == 'fetch':
        code = (head.split('\ndef key_name(', 1)[0] + "\nfetch(Path('/kaggle/working'))\n").encode()
        slug, kernels, datasets, competitions, result = FETCH, [], [], [], AUTHOR_RECEIPT
    else:
        if not re.fullmatch('[0-9a-f]{64}', seal_pin or ''):
            raise ValueError('Need exact verified author asset seal before offline processing')
        helper = run_path(str(HERE.parent / 'source_rank_fusion/real_trace_build.py'))['functions']
        blocks = ('from functools import lru_cache\nimport subprocess, sys\nimport numpy as np\ninputs = Path("/kaggle/input")',
                  common['METRIC_BOOTSTRAP'], helper(HERE / 'mfam_timstof_holdout_eligibility.py', ('verified_train',)),
                  helper(HERE / 'met4dx_metadata_admission.py', ('train_exposure',)),
                  helper(HERE.parent / 'source_rank_fusion/casmi2022_holdout_exposure.py', ('heavy_atoms',)),
                  helper(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                  helper(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
                  helper(HERE.parent / 'library_support/iqamdb_training_peak_delta.py', ('match_type',)),
                  f'audit(inputs, Path("/kaggle/working"), {seal_pin!r})')
        code = ('\n\n'.join((head, *blocks)) + '\n').encode()
        slug, kernels, datasets, competitions, result = AUDIT, [f'{OWNER}/{FETCH}/1'], [common['WHEEL'] + '/1'], [COMPETITION], RESULT
    compile(code, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=phase == 'fetch', competition_sources=competitions,
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    payload = (json.dumps(meta, indent=2, sort_keys=True) + '\n').encode()
    (out / 'run.py').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(payload)
    print(json.dumps(dict(ref=f'{OWNER}/{slug}/{version}', runtime_sha256=sha256(code).hexdigest(),
                          metadata_sha256=sha256(payload).hexdigest(), observer_output=result)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('fetch', 'audit'), default='fetch')
    parser.add_argument('--seal-pin')
    parser.add_argument('--version', type=int, default=1)
    build(**vars(parser.parse_args()))
