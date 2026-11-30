"""Audit direct public measurements against pinned CASMI reference assets on Kaggle CPU."""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import isfinite
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger
from c39_request_cache import identity_function
from cosine import near_peaks, normalize, near_duplicate

BASE_URL = 'https://library.gnps2.org/api/libraries/'
SOURCES = {
    'ZENOTOF-STEROID-LIBRARY': (949, 'https://doi.org/10.1021/acs.analchem.6c01204'),
    '3-HYDROXY-ACYL-AMIDES-LIBRARY': (726, 'https://doi.org/10.1128/msystems.00839-26'),
}
SOURCE_SHA = {
    'ZENOTOF-STEROID-LIBRARY': 'f3f8cadcde6b583d9e389bbf11fabb63e74c0ff2e9266544085149ae3c08c0ed',
    '3-HYDROXY-ACYL-AMIDES-LIBRARY': 'a4f5147192d95bb2386b1fd11fc7b60ec8d41bee94171ed52ec9ea91f49ae491',
}
TRAIN = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
MAIN = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
ADD = {
    '[M+H]+': 1.00727647, '[M-H]-': -1.00727647,
    '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M+NH4]+': 18.033823,
    '[M-H2O+H]+': -17.003288, '[M+H-H2O]+': -17.003288, '[M-H-H2O]-': -19.017841,
}


def locate(slug, name):
    p, = [p for p in inputs.rglob(name) if slug in p.parts]
    return p


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def number(value):
    try:
        value = float(str(value).split()[0])
    except (IndexError, TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def parse_library(name, expected, identity):
    url = BASE_URL + name + '/json'
    def fetch(path):
        with urlopen(Request(path, headers={'User-Agent': 'CASMI-public-reference-audit/1'}), timeout=80) as response:
            return response.read()
    raw = fetch(url)
    raw_hash = sha256(raw).hexdigest()
    if name in SOURCE_SHA and raw_hash != SOURCE_SHA[name]:
        raise ValueError(f'{name} source bytes changed')
    records = json.loads(raw)
    if len(records) != expected:
        raise ValueError(f'{name} version changed ({len(records)} spectra)')
    slim = fetch(BASE_URL + name + '/spectra')
    meta_by_index = {row['spectrum_index']:row for row in json.loads(slim)}
    if set(meta_by_index) != set(range(len(records))):
        raise ValueError(f'{name} JSON and slim inventory have different spectrum indexes')
    out, counts = [], Counter()
    for index, item in enumerate(records):
        fields = {str(k).upper().replace(' ', '_'):v for k,v in item['metadata'].items()}
        meta = meta_by_index[index]
        method = str(fields.get('FRAGMENTATION_METHOD') or '').upper()
        counts['method:'+method] += 1
        if method == 'EAD':
            continue
        if method not in ('CID', 'HCD') and not (name.startswith('3-HYDROXY-') and not method):
            counts['unsupported_method'] += 1
            continue
        smi = fields.get('SMILES') or meta.get('smiles')
        key = identity(smi)
        if key != identity(meta.get('smiles')):
            raise ValueError(f'{name}: integrated and slim chemical identities disagree at {index}')
        from_export = number(fields.get('PEPMASS_EXPERIMENTAL') or fields.get('PRECURSOR_MZ') or fields.get('PEPMASS'))
        from_index = number(meta.get('precursor_mz_experimental') or meta.get('precursor_mz'))
        if from_export is not None and from_index is not None and abs(from_export - from_index) > .02:
            raise ValueError(f'{name}: integrated and slim precursor mismatch at {index}')
        precursor = from_index or from_export
        adduct = str(fields.get('ADDUCT') or meta.get('adduct') or '').strip().replace(' ', '')
        if adduct == '[M+NH3+H]+':
            adduct = '[M+NH4]+'
            counts['ammonium_synonym'] += 1
        if not key or not precursor or adduct not in ADD:
            counts['invalid_label_or_precursor_or_adduct'] += 1
            continue
        peaks = np.asarray(item['peaks'], dtype=float)
        if peaks.ndim != 2 or peaks.shape[1] != 2:
            counts['invalid_peaks'] += 1
            continue
        spectrum = normalize(peaks[:, 0], peaks[:, 1])
        if spectrum is None or len(spectrum[0]) < 4:
            counts['invalid_peaks'] += 1
            continue
        mz, intensity = spectrum
        accession = meta['spectrum_id']
        in_record = str(fields.get('SPECTRUM_ID') or fields.get('SPECTRUMID') or '')
        if in_record.startswith(('GNPS2LIB', 'CCMSLIB')) and in_record != accession:
            raise ValueError(f'{name}: integrated and slim accession mismatch at {index}')
        counts['indexed_accession_with_native_row_number'] += int(in_record.isdecimal())
        out.append(dict(accession=accession, smiles=smi, key=key, adduct=adduct,
                        observed_mz=precursor, method=method or 'original HCD study',
                        source_record_id=in_record or None,
                        energy=number(fields.get('COLLISION_ENERGY')), scan_source=fields.get('SOURCE_SCAN_USI'),
                        peaks=list(zip(mz.tolist(), intensity.tolist())), library=name))
    print(name, counts, flush=True)
    return out, dict(rows=len(records), sha256=raw_hash, slim_sha256=sha256(slim).hexdigest(), archive=url,
                     exclusions_and_methods=counts, kept=len(out))


def reference_matches(new_rows, identity):
    """Find reference occurrences by normalized identity within 0.02 Da of the observed precursor."""
    selected = defaultdict(list)
    for row in new_rows:
        precursor = row['observed_mz']
        selected[row['key']].append((precursor, row['accession'], near_peaks(*np.asarray(row['peaks']).T, precursor)))
    masses = np.sort(np.array([row['observed_mz'] for row in new_rows]))
    matches = defaultdict(list)
    available = defaultdict(set)
    ledgers = {}
    for bank, slug, file in (
        ('A', 'casmi26-extlib-gnps-full', 'ext_meta.parquet'),
        ('B', 'casmi-2026-spectral-library-massbankharmonized', 'spectra.parquet'),
    ):
        path = locate(slug, file)
        df = pd.read_parquet(path)
        if bank == 'A':
            mzs = np.load(locate(slug, 'ext_mz.npy'), mmap_mode='r')
            weights = np.load(locate(slug, 'ext_in.npy'), mmap_mode='r')
            assert mzs.shape == weights.shape == (len(df), 128)
        ledgers[bank] = dict(rows=len(df), sha256=digest(path))
        precursors = pd.to_numeric(df.precursor_mz, errors='coerce').to_numpy()
        hits = np.searchsorted(masses, precursors + .02) > np.searchsorted(masses, precursors - .02)
        for record in df[hits].itertuples():
            source = str(record.source_library if bank == 'A' else record.source)
            exact = source.upper().split(':')[-1]
            if exact in SOURCES:
                available[exact].add(bank)
            if 'nist' in source.lower() or (bank == 'B' and bool(record.is_casmi_subset)):
                continue
            key = identity(record.normalized_smiles if bank == 'A' else record.smiles)
            candidate_rows = selected.get(key)
            if not candidate_rows:
                continue
            x = mzs[record.Index] if bank == 'A' else record.mzs
            weights_raw = np.square(weights[record.Index]) if bank == 'A' else record.intensities
            norm = normalize(x, weights_raw)
            if norm is None:
                continue
            r_mz = float(record.precursor_mz)
            existing = near_peaks(*norm, r_mz)
            for q_mz, accession, query in candidate_rows:
                if abs(q_mz - r_mz) <= .02:
                    matches[accession].append([bank, source, bool(near_duplicate(query, existing))])
        if bank == 'A':
            for source in df.source_library.dropna().unique():
                for name in SOURCES:
                    if name in str(source).upper():
                        available[name].add(bank)
    return matches, {name:sorted(available[name]) for name in SOURCES}, ledgers


def run(out):
    started = perf_counter()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    manifest, records = {}, []
    for name, (expected, paper) in SOURCES.items():
        rows, info = parse_library(name, expected, identify)
        if not rows:
            raise ValueError(f'No eligible labelled reference in {name}')
        records.extend(rows)
        manifest[name] = {**info, 'primary_paper':paper}
    train = locate('casmi26-natural-product-panel-benchmark', 'structures.parquet')
    main = locate('casmi26-v2-pool', 'pool_meta.parquet')
    if digest(train) != TRAIN or digest(main) != MAIN:
        raise ValueError('A comparator index changed')
    train_keys = pq.read_table(train, columns=['inchikey14', 'scorer_key']).to_pandas()
    indexed = set(train_keys.inchikey14.dropna()) | set(train_keys.scorer_key.dropna())
    pool = set(pq.read_table(main, columns=['key']).column('key').to_pylist())
    ref, already, banks = reference_matches(records, identify)
    audits = []
    for row in records:
        matches = ref.get(row['accession'], [])
        key = row['key'][0]
        audits.append({**{k:v for k,v in row.items() if k != 'peaks'},
                       'in_train_structure_index':key in indexed, 'in_main_structure_index':key in pool,
                       'comparator_spectra':len(matches), 'near_copy_count':sum(r[2] for r in matches),
                       'comparator_sources':sorted({tuple(r[:2]) for r in matches})})
    for name in SOURCES:
        rows = [r for r in audits if r['library'] == name]
        info = manifest[name]
        info.update(by_adduct=Counter(r['adduct'] for r in rows), found_source_tag=already[name],
                    identities=len({r['key'] for r in rows}),
                    outside_train_index=len({r['key'] for r in rows if not r['in_train_structure_index']}),
                    outside_main_index=len({r['key'] for r in rows if not r['in_main_structure_index']}),
                    rows_without_same_identity_and_precursor=sum(not r['comparator_spectra'] for r in rows),
                    rows_without_near_copy_in_external_refs=sum(not r['near_copy_count'] for r in rows))
    output = out / 'reference_delta_rows.json'
    output.write_text(json.dumps(audits, separators=(',', ':'))+'\n')
    (out/'reference_delta_audit.json').write_text(json.dumps(dict(
        status='scored', sources=manifest, comparators=banks, competition_submission=False,
        train_structure_index_sha256=TRAIN, main_structure_index_sha256=MAIN,
        spectra_license='GNPS direct contributor reference entries CC0 by default',
        rows_sha256=digest(output), seconds=perf_counter()-started), indent=2)+'\n')
    print(manifest, flush=True)
