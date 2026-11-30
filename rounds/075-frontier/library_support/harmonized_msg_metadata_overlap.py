"""Audit MassSpecGym reference availability on the frozen FT holdout using metadata only."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import learned_peak_pairs as base
from msnlib_v8_query_coverage import LIBRARIES, digest, mounted


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-harmonized-msg-metadata'
ASSET_REF = f'{OWNER}/{SLUG}-assets/1'
HELD_REF = f'{base.OWNER}/{base.SLUG}-prep-blind/{base.PREPARATION_VERSION}'
HELD_PIN = '57076979ec3912809f4b0de29ee86d48fbb645497bf5e493efc0057e39842c75'
META = 'harmonized_msg_metadata.parquet'
ASSET_SEAL = 'harmonized_msg_metadata_seal.json'
RESULT = 'harmonized_msg_overlap.json'
FIELDS = ('source_id', 'smiles', 'precursor_mz', 'adduct', 'source_instrument', 'peak_count')
EXPECTED_ADDUCTS = {'[M+H]+': 46994, '[M+Na]+': 7351}


def precursor(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) and number > 0 else None


def meta_rows(stream, retain_peak_lines=False):
    group = None
    for line in stream:
        text = line.strip()
        if text == 'BEGIN IONS':
            if group is not None:
                raise ValueError('Unexpected nested MGF record')
            group, peaks = {}, [] if retain_peak_lines else 0
        elif text == 'END IONS':
            if group is None:
                raise ValueError('Unexpected MGF record end')
            yield group, peaks
            group = None
        elif group is not None and text and not text.startswith(('#', ';')):
            if '=' in text:
                name, value = text.split('=', 1)
                name = re.sub('[^A-Z0-9]', '', name.upper())
                value = value.strip()
                if name in ('SOURCEDATASET', 'SOURCERECORDID', 'IDENTIFIER', 'SMILES', 'PEPMASS', 'SOURCEINSTRUMENT', 'ADDUCT'):
                    if group.setdefault(name, value) != value:
                        raise ValueError('Conflicting required MGF metadata within one record')
            elif text[0].isdigit() or text[0] in '.+-':
                if retain_peak_lines:
                    peaks.append(text)
                else:
                    peaks += 1
    if group is not None:
        raise ValueError('Truncated MGF record')


def stage_assets(out, census_pin):
    from io import TextIOWrapper
    from tempfile import TemporaryDirectory
    import shutil
    import subprocess

    import pyarrow as pa
    import pyarrow.parquet as pq

    def select(stream):
        rows, seen, ion_counts = [], set(), Counter()
        sources = Counter()
        for record, peaks in meta_rows(stream):
            source = record.get('SOURCEDATASET')
            sources[source] += 1
            if source != 'MassSpecGym':
                continue
            source_id = record.get('SOURCERECORDID', '')
            if (not re.fullmatch('MassSpecGymID[0-9]+', source_id) or source_id in seen
                    or source_id != record.get('IDENTIFIER')):
                raise ValueError('Expected explicit and unique matching author MassSpecGym identifiers')
            seen.add(source_id)
            ion = record.get('ADDUCT')
            ion_counts[ion] += 1
            mz = precursor(record.get('PEPMASS', '').split()[0]) if record.get('PEPMASS') else None
            if mz is None or not record.get('SMILES') or not 3 <= peaks <= 128:
                raise ValueError('Incomplete precursor, peak count or structure in verified MassSpecGym metadata')
            rows.append(dict(zip(FIELDS, (source_id, record['SMILES'], mz, ion,
                                          record.get('SOURCEINSTRUMENT', ''), peaks), strict=True)))
        if sources != {'MassSpecGym': 54345, 'GNPS': 389560} or ion_counts != EXPECTED_ADDUCTS:
            raise ValueError('Released provenance or adduct census differs from the independently verified census')
        return rows, sources, ion_counts

    with TemporaryDirectory(prefix='harmonized-msg-metadata-') as work:
        path = Path(work) / FILE
        size = download(path)
        try:
            import zstandard
        except ImportError:
            executable = shutil.which('zstd')
            if executable is None:
                raise RuntimeError('No Zstandard reader in the CPU runtime')
            with subprocess.Popen([executable, '-dc', str(path)], stdout=subprocess.PIPE, text=True) as proc:
                rows, sources, ions = select(proc.stdout)
                if proc.wait() != 0:
                    raise RuntimeError('Zstandard process returned nonzero')
        else:
            with path.open('rb') as packed, zstandard.ZstdDecompressor().stream_reader(packed) as binary:
                with TextIOWrapper(binary, encoding='utf-8') as text:
                    rows, sources, ions = select(text)
    pq.write_table(pa.Table.from_pylist(rows), out / META, compression='zstd')
    result = dict(status='sealed', census_sha256=census_pin, release_sha256=RELEASE_SHA, source=RECORD,
                  release_md5=RELEASE_MD5, compressed_bytes=size, published_license='CC-BY-4.0',
                  authors_source='MassSpecGym', source_counts=dict(sources), adduct_counts=dict(ions),
                  metadata_sha256=file_sha(out / META), rows=len(rows), preserved_columns=list(FIELDS),
                  includes_gnps_records=False, peak_arrays_exported=False, competition_inputs=False,
                  competition_submission=False)
    emit(out / ASSET_SEAL, result)
    print(json.dumps(result), flush=True)


def compare(inputs, out, spec, public):
    from bisect import bisect_left, bisect_right
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    held, _, held_seal = read_preparation(inputs, spec, 'blind')
    if len(held) != 1335 or held_seal['label_columns']:
        raise ValueError('Expected exact unlabeled source-held FT preparation')
    official_train = source_train(inputs)
    train = pq.ParquetFile(official_train)
    projected = fetch(train, {r['offset'] for r in held.values()}, META_COLUMNS)
    describe, identify = chemistry_factory(), identity_function()
    queries = {}
    for alias, witness in held.items():
        raw = projected[witness['offset']]
        instrument = channel(raw)
        modeled = describe(raw['normalized_smiles'])
        identity = identify(raw['normalized_smiles'])
        mz = precursor(raw['precursor_mz'])
        if (instrument is None or instrument[0] != witness['source'] or modeled is None or not modeled[2]
                or modeled[1] != witness['scaffold'] or identity is None or mz is None
                or alias != code_hash(f"anonymous-query/{SEED}/{witness['offset']}")[:24]
                or raw['adduct'] not in ADDUCTS):
            raise ValueError('Held acquisition, frozen generic scaffold, or original query ID changed')
        theoretical = abs(modeled[4] - mz - NEUTRAL_SHIFT[raw['adduct']]) <= max(.003, modeled[4] * 1e-5)
        queries[alias] = (raw['adduct'], mz, witness['source'], identity, theoretical)

    windows = sorted((q[1], alias) for alias, q in queries.items())
    masses = [mz for mz, _ in windows]
    target_identities = {q[3] for q in queries.values()}
    composition = {key[1] for key in target_identities}

    @lru_cache(maxsize=55000)
    def possible_identity(smiles):
        try:
            molecule = Chem.MolFromSmiles(smiles) if smiles else None
        except (ValueError, TypeError, RuntimeError):
            return None
        if molecule is None:
            return None
        counts = tuple(sorted(Counter(atom.GetSymbol() for atom in molecule.GetAtoms() if atom.GetSymbol() != 'H').items()))
        return identify(smiles) if counts in composition else None

    def cases(smiles, reference_mz):
        mz = precursor(reference_mz)
        if mz is None or mz <= 40:
            return
        lo = bisect_left(masses, (mz - .002) / (1. + 1e-5))
        hi = bisect_right(masses, (mz + .002) / (1. - 1e-5))
        identity = possible_identity(smiles) if lo < hi else None
        if identity in target_identities:
            for _, alias in windows[lo:hi]:
                adduct, _, study, truth, theoretical = queries[alias]
                if theoretical and truth == identity:
                    yield alias, adduct, study

    path = kernel_file(inputs, ASSET_REF, ASSET_SEAL)
    asset = json.loads(pin(path, public['seal_sha256']).read_bytes())
    if (asset['status'] != 'sealed' or asset['census_sha256'] != public['census_sha256']
            or asset['release_sha256'] != RELEASE_SHA or asset['adduct_counts'] != EXPECTED_ADDUCTS
            or asset['includes_gnps_records'] or asset['peak_arrays_exported'] or asset['competition_inputs']
            or asset['rows'] != 54345 or asset['preserved_columns'] != list(FIELDS)):
        raise ValueError('Unverified MassSpecGym-only public metadata asset')
    readings = defaultdict(Counter)
    rows = pq.ParquetFile(pin(path.with_name(META), asset['metadata_sha256']))
    if rows.metadata.num_rows != asset['rows']:
        raise ValueError('Public metadata row count changed')
    for batch in rows.iter_batches(columns=list(FIELDS)):
        for row in batch.to_pylist():
            if row['adduct'] != '[M+H]+' or row['peak_count'] < 4:
                continue
            for alias, ion, _ in cases(row['smiles'], row['precursor_mz']):
                if ion == row['adduct']:
                    readings[alias]['msg_same_adduct'] += 1
                    if is_ft(norm(row['source_instrument'])):
                        readings[alias]['msg_same_adduct_ft'] += 1

    for batch in train.iter_batches(columns=list(META_COLUMNS), batch_size=32768):
        for row in batch.to_pylist():
            if row['adduct'] not in ADDUCTS or (row['num_peaks'] or 0) < 4:
                continue
            source = norm(row['ingest_lib'])
            for alias, ion, query_study in cases(row['normalized_smiles'], row['precursor_mz']):
                if ion == row['adduct']:
                    readings[alias]['train_any_same_adduct'] += 1
                    if source != query_study:
                        readings[alias]['train_other_source_same_adduct'] += 1
                        if source in BANK_SOURCES:
                            readings[alias]['old_five_source_same_adduct'] += 1

    for bank, (ref, filename, digest_pin) in zip(('A', 'B'), LIBRARIES, strict=True):
        table = pq.ParquetFile(mounted(inputs, ref, filename, digest_pin))
        column = 'normalized_smiles' if bank == 'A' else 'smiles'
        for batch in table.iter_batches(columns=[column, 'precursor_mz'], batch_size=16384):
            for row in batch.to_pylist():
                for alias, _, _ in cases(row[column], row['precursor_mz']):
                    readings[alias][f'apex_{bank}_identity_precursor_upper'] += 1

    def summarize(ids):
        result = Counter(queries=len(ids), protonated_queries=sum(queries[alias][0] == '[M+H]+' for alias in ids))
        for alias in ids:
            v = readings[alias]
            if v['msg_same_adduct']:
                result['public_matches'] += 1
                if not v['old_five_source_same_adduct']:
                    result['public_without_old_five_source'] += 1
                if not (v['train_other_source_same_adduct'] or v['apex_A_identity_precursor_upper']
                        or v['apex_B_identity_precursor_upper']):
                    result['public_without_any_old_metadata_window'] += 1
            if v['msg_same_adduct_ft']:
                result['public_ft_matches'] += 1
                if not v['old_five_source_same_adduct']:
                    result['public_ft_without_old_five_source'] += 1
        return dict(result)

    source_results = {study: summarize([alias for alias, values in queries.items() if values[2] == study])
                      for study in HELD_QUERY}
    result = dict(status='audited', heldout=spec, public_asset=public, train_sha256=TRAIN_SHA, apex_pins=LIBRARIES,
                  strata={'all': summarize(list(queries)), **source_results}, totals=dict(Counter(
                      field for rows in readings.values() for field, n in rows.items() if n)),
                  scope='Exact identities and precursor windows. All-train counts can include held acquisitions. '
                        'Novelty counts exclude same-study training references and conservatively count APEX metadata without adduct knowledge. '
                        'Peak equivalence and ranking are unmeasured.',
                  competition_submission=False, individual_rows_exported=False)
    emit(out / RESULT, result)
    print(json.dumps(result), flush=True)


def build(stage, out, asset_seal=None):
    census = json.loads((REFS / '075-harmonized-reference-provenance-2026-11-30.json').read_bytes())['stages']['census']
    evidence = census['result']
    if (census['status'] != 'VERIFIED' or evidence['spectra'] != 443905
            or sorted(evidence['metadata_vocabularies']['SOURCEDATASET']['common']) != [['GNPS', 389560], ['MassSpecGym', 54345]]
            or dict(evidence['metadata_vocabularies']['ADDUCT']['common']) != EXPECTED_ADDUCTS
            or evidence['competition_inputs'] or evidence['spectra_exported']):
        raise ValueError('The independent publisher provenance census is missing or mismatched')
    census_pin = census['result_sha256']
    release = run_path(str(HERE.parent / 'source_rank_fusion/harmonized_reference_provenance.py'))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: release[name] for name in ('RECORD', 'FILE', 'RELEASE_SHA', 'RELEASE_MD5', 'CEILING_BYTES')}
    constants.update({name: globals()[name] for name in ('META', 'ASSET_SEAL', 'RESULT', 'FIELDS', 'EXPECTED_ADDUCTS', 'ASSET_REF')})
    if evidence['publisher_sha256'] != constants['RELEASE_SHA']:
        raise ValueError('The verified release SHA-256 differs from the asset extraction pin')
    startup = ('import json, re\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
               'out = Path("/kaggle/working")\ninputs = Path("/kaggle/input")')
    hooks, datasets, competitions, kernels = (), [], [], []
    if stage == 'assets' and asset_seal is None:
        functions = (base.file_sha, base.emit, release['download'], precursor, meta_rows, stage_assets)
        call = f'stage_assets(out, {census_pin!r})'
        outputs = [ASSET_SEAL, META]
    elif stage == 'overlap' and re.fullmatch('[a-f0-9]{64}', asset_seal or ''):
        constants.update({k: getattr(base, k) for k in ('TRAIN_SHA', 'COMPETITION', 'ROLE_SCOPE', 'FIT_QUERY', 'HELD_QUERY',
                          'BLIND_ROWS', 'BLIND_DATA', 'SEAL', 'ADDUCTS', 'BANK_SOURCES', 'SEED', 'MAX_ALTERNATIVES', 'META_COLUMNS')})
        constants.update(LIBRARIES=LIBRARIES, NEUTRAL_SHIFT={'[M+H]+': -1.007276, '[M-H]-': 1.007276})
        def single_function_text(path, name):
            text = path.read_text()
            fn, = (node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name)
            return ast.get_source_segment(text, fn)

        hooks = ('import sys, subprocess, numpy as np, pyarrow.parquet as pq', common['METRIC_BOOTSTRAP'],
                 'from rdkit import Chem', single_function_text(HERE / 'run.py', 'norm'),
                 single_function_text(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'))
        functions = (base.file_sha, base.emit, base.pin, base.kernel_file, base.read_preparation, base.fetch, base.source_train,
                     base.code_hash, base.is_ft, base.channel, base.chemistry_factory, precursor, digest, mounted, compare)
        datasets = [common['WHEEL'] + '/1', *(row[0] for row in LIBRARIES)]
        competitions, kernels = [base.COMPETITION], [HELD_REF, ASSET_REF]
        spec = dict(ref=HELD_REF, sha256=HELD_PIN)
        public = dict(ref=ASSET_REF, seal_sha256=asset_seal, census_sha256=census_pin)
        call = f'compare(inputs, out, {spec!r}, {public!r})'
        outputs = [RESULT]
    else:
        raise ValueError('Offline overlap requires the exact public metadata seal after asset verification')
    source = '\n\n'.join((startup, *hooks, '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           *map(getsource, functions), call)) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(source, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=stage == 'assets', kernel_sources=kernels,
                    competition_sources=competitions, dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{slug}/1', outputs=outputs, runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), prior_census_sha256=census_pin)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['assets', 'overlap'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-seal')
    print(json.dumps(build(**vars(parser.parse_args()))))
