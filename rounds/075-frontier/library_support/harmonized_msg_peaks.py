"""Stage public MassSpecGym peaks and evaluate only their incremental FT-panel retrieval."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import harmonized_msg_metadata_overlap as public
import learned_peak_pairs as base
import learned_peak_pairs_ft_recall as ft


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-harmonized-msg-peaks'
ASSET_REF, BLIND_REF = (f'{base.OWNER}/{SLUG}-{stage}/1' for stage in ('assets', 'blind'))
FT_REF = f'{base.OWNER}/{ft.SLUG}-blind/1'
ASSET = 'msg_public_peaks.parquet'
ASSET_SEAL = 'msg_public_peaks_seal.json'
BLIND = 'msg_public_candidates.json'
BLIND_SEAL = 'msg_public_candidates_seal.json'
SCORE = 'msg_public_grade.json'
QUERY_ROWS = 1335
SOURCE_COUNTS = {'GNPS': 389560, 'MassSpecGym': 54345}
ARMS = ('real', 'wrong')


def stream_public(path, select):
    from io import TextIOWrapper
    import shutil
    import subprocess

    try:
        import zstandard
    except ImportError:
        command = shutil.which('zstd')
        if not command:
            raise RuntimeError('Kaggle runtime lacks a Zstandard reader')
        with subprocess.Popen([command, '-dc', str(path)], stdout=subprocess.PIPE, text=True) as process:
            select(process.stdout)
            if process.wait():
                raise RuntimeError('Public release decompression failed')
    else:
        with path.open('rb') as payload, zstandard.ZstdDecompressor().stream_reader(payload) as source:
            with TextIOWrapper(source, encoding='utf-8') as stream:
                select(stream)


def stage_public(out, previous):
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq

    records, columns, seen = [], {name: [] for name in SCANS_COLUMNS}, set()
    sources, ions = Counter(), Counter()

    def select(stream):
        for fields, peak_lines in meta_rows(stream, retain_peak_lines=True):
            source = fields.get('SOURCEDATASET')
            sources[source] += 1
            if source != 'MassSpecGym':
                continue
            identity = fields.get('SOURCERECORDID', '')
            ion = fields.get('ADDUCT')
            mz = precursor(fields.get('PEPMASS', '').split()[0]) if fields.get('PEPMASS') else None
            if (not re.fullmatch(r'MassSpecGymID[0-9]+', identity) or identity in seen
                    or identity != fields.get('IDENTIFIER') or not fields.get('SMILES')
                    or mz is None or not 3 <= len(peak_lines) <= 128):
                raise ValueError('Released MassSpecGym metadata or peak count changed')
            values = [tuple(map(float, line.split()[:2])) for line in peak_lines]
            if any(len(pair) != 2 or not all(map(isfinite, pair)) for pair in values):
                raise ValueError('A released MassSpecGym spectrum contains malformed peaks')
            seen.add(identity)
            ions[ion] += 1
            records.append(dict(zip(FIELDS, (identity, fields['SMILES'], mz, ion,
                                             fields.get('SOURCEINSTRUMENT', ''), len(values)), strict=True)))
            for name, numbers in zip(SCANS_COLUMNS, zip(*values, strict=True), strict=True):
                columns[name].append(list(numbers))

    with TemporaryDirectory(prefix='msg-public-release-') as folder:
        tmp = Path(folder)
        release = tmp / FILE
        length = download(release)
        stream_public(release, select)
        if sources != SOURCE_COUNTS or ions != EXPECTED_ADDUCTS or length != previous['compressed_bytes']:
            raise ValueError('Source, adduct or archive census differs from the verified release')
        table = pa.Table.from_pylist(records)
        check = tmp / 'metadata.parquet'
        pq.write_table(table, check, compression='zstd')
        pin(check, previous['metadata_sha256'])

    for name, value in columns.items():
        table = table.append_column(name, pa.array(value, type=pa.list_(pa.float64())))
    pq.write_table(table, out / ASSET, compression='zstd')
    result = dict(status='sealed', release_sha256=RELEASE_SHA, release_md5=RELEASE_MD5,
                  license='CC-BY-4.0', metadata=previous, rows=len(records), sources=dict(sources),
                  adducts=dict(ions), peaks_sha256=file_sha(out / ASSET),
                  includes_gnps_records=False, competition_inputs=False, competition_submission=False)
    publish(out, ASSET_SEAL, result)


def publish(out, name, result):
    emit(out / name, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def peak_asset(inputs, spec, previous):
    path = pin(kernel_file(inputs, spec['ref'], ASSET_SEAL), spec['sha256'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['release_sha256'] != RELEASE_SHA
            or seal['release_md5'] != RELEASE_MD5 or seal['license'] != 'CC-BY-4.0'
            or seal['metadata'] != previous or seal['sources'] != SOURCE_COUNTS or seal['adducts'] != EXPECTED_ADDUCTS
            or seal['rows'] != SOURCE_COUNTS['MassSpecGym'] or seal['includes_gnps_records']
            or seal['competition_inputs'] or seal['competition_submission']):
        raise ValueError('Unverified exact MassSpecGym peak asset')
    table = pq.ParquetFile(pin(path.with_name(ASSET), seal['peaks_sha256']))
    if (table.metadata.num_rows != seal['rows']
            or tuple(table.schema_arrow.names) != (*FIELDS, *SCANS_COLUMNS)):
        raise ValueError('Public peak asset has unexpected coverage or columns')
    return table


def existing_ft(inputs, held_spec, ft_spec, held):
    path = pin(kernel_file(inputs, ft_spec['ref'], SEAL_FT), ft_spec['sha256'])
    value = json.loads(path.read_bytes())
    if (value['status'] != 'sealed' or value['blind'] != held_spec or value['source_sha256'] != TRAIN_SHA
            or value['scope'] != FT_SCOPE or value['label_columns'] or value['queries'] != QUERY_ROWS
            or value['competition_submission']):
        raise ValueError('The FT baseline is incompatible with the frozen panel')
    rows = json.loads(pin(path.with_name(PREDICTIONS_FT), value['outputs'][PREDICTIONS_FT]).read_bytes())
    if rows.keys() != held.keys() or any(set(arms) != {'standard', 'strict'} for arms in rows.values()):
        raise ValueError('The verified FT baseline is missing queries or arms')
    return {alias: arms['strict'] for alias, arms in rows.items()}


def verify_runtime():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact metric RDKit')


def near_replica(left, right):
    if left[4] == right[4]:
        return True
    similarity, aligned = dot(left, right, core=True)
    return similarity >= .95 and aligned >= .70 * min(len(left[2]), len(right[2]))


def public_bank(table, roster, census):
    populated = sorted((row['precursor_mz'], alias) for alias, (row, _) in roster.items()
                       if row['adduct'] == '[M+H]+')
    centers = np.asarray([mass for mass, _ in populated])
    aliases = [alias for _, alias in populated]
    describe = chemistry_factory()
    bank = defaultdict(lambda: defaultdict(list))
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row['adduct'] != '[M+H]+' or row['peak_count'] < 4 or row['precursor_mz'] <= 40:
                continue
            mass = row['precursor_mz']
            lo = np.searchsorted(centers, (mass - .002) / (1. + 1e-5), 'left')
            hi = np.searchsorted(centers, (mass + .002) / (1. - 1e-5), 'right')
            if lo == hi:
                continue
            known = describe(row['smiles'])
            if known is None or not known[2]:
                continue
            aligned = peaks(row, False)
            if aligned is None:
                census['public_unusable_core'] += 1
                continue
            key, _, _, _, exact = known
            accession = row['source_id']
            order = code_hash(f'public-msg/{SEED}/{accession}')
            census['public_physical_references'] += 1
            for index in range(lo, hi):
                if abs(exact - centers[index] - NEUTRAL_SHIFT['[M+H]+']) <= max(.003, exact * 1e-5):
                    bank[aliases[index]][key].append((order, accession, aligned))
                    census['public_query_reference_pairs'] += 1
    return bank


def score_public(roster, held, baseline, raw, bank, census):
    predictions = {}
    for alias, (query_row, real) in roster.items():
        control = held[alias]['control_offset']
        wrong = None
        if control is not None:
            scan = raw[control]
            center, mass = query_row['precursor_mz'], scan['precursor_mz']
            if (channel(scan) != channel(query_row) or scan['adduct'] != query_row['adduct']
                    or abs(mass - center) > center * 1.000001e-5):
                raise ValueError('The detached near-mass control differs from its frozen acquisition')
            wrong = peaks(scan, True)
        result = {'real': [], 'wrong': [] if wrong is not None else None}
        old_refs = {key: peaks(raw[offset], False) for key, _, offset in baseline[alias]}
        for key, refs in bank.get(alias, {}).items():
            unique = []
            for _, accession, reference in sorted(refs, key=lambda row: row[:2]):
                if near_replica(real, reference) or (wrong is not None and near_replica(wrong, reference)):
                    census['public_query_or_control_near_copies'] += 1
                    continue
                prev = old_refs.get(key)
                if prev is not None and near_replica(prev, reference):
                    census['public_existing_ft_near_copies'] += 1
                    continue
                if any(near_replica(other, reference) for _, other in unique):
                    census['public_within_identity_near_copies'] += 1
                    continue
                unique.append((accession, reference))
                if len(unique) == MAX_REFS:
                    break
            for arm, query in zip(ARMS, (real, wrong), strict=True):
                if query is None:
                    continue
                scores = []
                for accession, reference in unique:
                    weights = matches(query, reference)
                    if len(weights) >= 4:
                        scores.append((sum(value[0] for value in weights), accession))
                if scores:
                    score, accession = min(scores, key=lambda item: (-item[0], item[1]))
                    result[arm].append((key, score, accession))
        predictions[alias] = {arm: None if result[arm] is None else
                              sorted(result[arm], key=lambda item: (-item[1], item[0]))[:MAX_ALTERNATIVES]
                              for arm in ARMS}
    return predictions


def blind_public(inputs, out, refs, previous):
    verify_runtime()
    held, _, held_seal = read_preparation(inputs, refs['held'], 'blind')
    if held_seal['label_columns'] or len(held) != QUERY_ROWS:
        raise ValueError('Unexpected frozen FT panel')
    baseline = existing_ft(inputs, refs['held'], refs['ft'], held)
    train = pq.ParquetFile(source_train(inputs))
    roster = physical_roster(train, held)
    offsets = {offset for arm in baseline.values() for _, _, offset in arm}
    offsets.update(row['control_offset'] for row in held.values() if row['control_offset'] is not None)
    raw = fetch(train, offsets, QUERY_COLUMNS)
    table = peak_asset(inputs, refs['asset'], previous)
    census = Counter()
    bank = public_bank(table, roster, census)
    predictions = score_public(roster, held, baseline, raw, bank, census)
    value = dict(status='sealed', refs=refs, queries=len(held), census=dict(census),
                 no_query_truth_projected=True, competition_submission=False,
                 blind_sha256=emit(out / BLIND, predictions))
    publish(out, BLIND_SEAL, value)


def check_order(candidates):
    if (len(candidates) > MAX_ALTERNATIVES or len({entry[0] for entry in candidates}) != len(candidates)
            or candidates != sorted(candidates, key=lambda entry: (-entry[1], entry[0]))
            or any(not isfinite(score) or not 0. <= score <= 1.000001 for _, score, _ in candidates)):
        raise ValueError('Unverified public candidate order or score')


def current_contest(stock, cosine, strict):
    combined = combine(stock, cosine, strict)
    score = dict(zip(stock, cosine, strict=True))
    if combined != stock or not stock or cosine[0] < LOCK:
        for identity, value, _ in strict:
            score[identity] = max(score.get(identity, -1.), value)
    return combined, [score[key] for key in combined]


def grade_public(inputs, out, refs, previous):
    verify_runtime()
    held, arrays, held_seal = read_preparation(inputs, refs['held'], 'blind')
    baseline = existing_ft(inputs, refs['held'], refs['ft'], held)
    pred = pin(kernel_file(inputs, refs['blind']['ref'], BLIND_SEAL), refs['blind']['sha256'])
    seal = json.loads(pred.read_bytes())
    if (seal['status'] != 'sealed' or seal['refs'] != {k: v for k, v in refs.items() if k != 'blind'}
            or seal['queries'] != QUERY_ROWS or not seal['no_query_truth_projected'] or seal['competition_submission']):
        raise ValueError('The candidate file does not attest the frozen blind experiment')
    rows = json.loads(pin(pred.with_name(BLIND), seal['blind_sha256']).read_bytes())
    if rows.keys() != held.keys():
        raise ValueError('Public predictions do not cover the same frozen FT panel')
    train = pq.ParquetFile(source_train(inputs))
    labels = fetch(train, {row['offset'] for row in held.values()}, META_COLUMNS)
    describe = chemistry_factory()
    view = read_arrays(arrays, held_seal['coverage']['spectra_pairs'], ('real', 'wrong', 'zero'))['real'][2]
    used = {source_id for row in rows.values() for records in row.values() if records is not None
            for _, _, source_id in records}
    table = peak_asset(inputs, refs['asset'], previous)
    references = {}
    for batch in table.iter_batches(columns=list(FIELDS), batch_size=8192):
        for row in batch.to_pylist():
            if row['source_id'] in used:
                references[row['source_id']] = row
    if references.keys() != used:
        raise ValueError('Predictions use an unverified public accession')
    scored = []
    for alias, original in held.items():
        label = labels[original['offset']]
        truth, scaffold, held_bucket, _, _ = describe(label['normalized_smiles'])
        if (not held_bucket or scaffold != original['scaffold'] or channel(label) is None
                or channel(label)[0] != original['source']):
            raise ValueError('Detached labels do not identify the original frozen query')
        stock = original['candidate_ids']
        cosine = view[original['start']:original['start'] + original['size'], 0].tolist()
        current, current_cosine = current_contest(stock, cosine, baseline[alias])
        orders = dict(current=current)
        if set(rows[alias]) != set(ARMS) or rows[alias]['real'] is None:
            raise ValueError('An arm is missing from the exact query')
        for arm, candidates in rows[alias].items():
            if candidates is None:
                continue
            check_order(candidates)
            center = label['precursor_mz']
            for identity, _, source_id in candidates:
                ref = references[source_id]
                info = describe(ref['smiles'])
                mass = ref['precursor_mz']
                if (info is None or info[0] != identity or not info[2] or ref['peak_count'] < 4
                        or ref['adduct'] != label['adduct'] or ref['adduct'] != '[M+H]+'
                        or abs(center - mass) > center * 1e-5 + .002
                        or abs(info[4] - center - NEUTRAL_SHIFT['[M+H]+']) > max(.003, info[4] * 1e-5)):
                    raise ValueError('Public candidate cannot be reconstructed from its identity and window')
            orders[f'empty_{arm}'] = current or [row[0] for row in candidates]
            orders[f'union_{arm}'] = combine(current, current_cosine, candidates)
        ranks = {arm: slate.index(truth) + 1 if truth in slate else 0 for arm, slate in orders.items()}
        scored.append(dict(scaffold=scaffold, source=original['source'], empty=not current,
                           ion=label['adduct'], **ranks))
    baseline_check = metrics(scored, 'current', 'current')
    if ((len(scored), baseline_check['top1'], baseline_check['top25']) != (QUERY_ROWS, 318, 354)
            or abs(baseline_check['mrr25'] - .25031924380238985) > 1e-12):
        raise ValueError('The previously verified FT union does not reproduce')
    strata = {
        'all': scored,
        'pluskal_ms2': [r for r in scored if r['source'] == 'pluskal_ms2'],
        'riken': [r for r in scored if r['source'] == 'riken'],
        'current_empty': [r for r in scored if r['empty']],
        'paired_wrong_protonated': [r for r in scored if 'union_wrong' in r and r['ion'] == '[M+H]+'],
    }
    results = {name: {arm: metrics(records, arm, 'current')
                      for arm in ('current', 'empty_real', 'union_real',
                                  *(() if name != 'paired_wrong_protonated' else ('empty_wrong', 'union_wrong')))}
               for name, records in strata.items()}
    paired = strata['paired_wrong_protonated']
    results['paired_wrong_protonated']['empty_real_minus_wrong'] = metrics(paired, 'empty_real', 'empty_wrong')
    results['paired_wrong_protonated']['union_real_minus_wrong'] = metrics(paired, 'union_real', 'union_wrong')
    publish(out, SCORE, dict(status='verified', refs=refs, blinded=seal['census'], results=results,
                             individual_rows_exported=False, competition_submission=False))


def build(stage, out, asset_seal=None, blind_seal=None, owner=base.OWNER):
    from ast import FunctionDef, get_source_segment, parse

    if owner != base.OWNER and (stage != 'assets' or owner not in ('qingyu1232', 'ccjjllt')):
        raise ValueError('Only the reproducible public asset can be staged on the production owner')
    metadata_receipt = (public.REFS / '075-harmonized-msg-metadata-2026-11-30.json').read_bytes()
    metadata = json.loads(metadata_receipt)['stages']['assets']
    previous = metadata['result']
    previous_bytes = json.dumps(previous, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
    release = run_path(str(HERE.parent / 'source_rank_fusion/harmonized_reference_provenance.py'))
    old_ft = (public.REFS / '075-library-learned-peak-pairs-ft-recall-2026-11-30.json').read_bytes()
    verified_ft = json.loads(old_ft)['stages']
    baseline = verified_ft['blind']
    if (sha256(previous_bytes.encode()).hexdigest() != metadata['seal_sha256']
            or metadata['status'] != 'VERIFIED' or metadata['ref'] != public.ASSET_REF
            or metadata['kaggle_status'] != 'COMPLETE' or previous['status'] != 'sealed'
            or previous['release_sha256'] != release['RELEASE_SHA']
            or previous['release_md5'] != release['RELEASE_MD5']
            or previous['authors_source'] != 'MassSpecGym' or previous['source_counts'] != SOURCE_COUNTS
            or previous['adduct_counts'] != public.EXPECTED_ADDUCTS or previous['includes_gnps_records']
            or previous['peak_arrays_exported'] or previous['competition_inputs']
            or baseline['status'] != 'VERIFIED_BLIND' or baseline['ref'] != FT_REF
            or baseline['kernel_status'] != 'COMPLETE' or verified_ft['grade']['status'] != 'VERIFIED'):
        raise ValueError('The exact preceding public release or independently graded FT baseline is unverified')

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    startup = ('import json, re\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")')
    constants = {name: release[name] for name in ('RECORD', 'FILE', 'RELEASE_SHA', 'RELEASE_MD5', 'CEILING_BYTES')}
    constants.update({name: getattr(public, name) for name in ('FIELDS', 'EXPECTED_ADDUCTS')})
    constants.update({name: globals()[name] for name in ('ASSET', 'ASSET_SEAL', 'BLIND', 'BLIND_SEAL', 'SCORE', 'ARMS',
                                                        'QUERY_ROWS', 'SOURCE_COUNTS')})
    constants['SCANS_COLUMNS'] = base.SCANS_COLUMNS
    methods = (base.file_sha, base.emit, base.pin, publish)
    hooks, mounts, competitions, datasets = (), [], [], []

    if stage == 'assets' and asset_seal is None and blind_seal is None:
        methods += (release['download'], public.precursor, public.meta_rows, stream_public, stage_public)
        call = f'stage_public(out, {previous!r})'
        outputs = (ASSET, ASSET_SEAL)
    elif (re.fullmatch('[0-9a-f]{64}', asset_seal or '')
          and ((stage == 'blind' and blind_seal is None)
               or (stage == 'grade' and re.fullmatch('[0-9a-f]{64}', blind_seal or '')))):
        native = (HERE / 'run.py').read_text()
        snippets = {node.name: get_source_segment(native, node) for node in parse(native).body
                    if isinstance(node, FunctionDef) and node.name in ('norm', 'peaks', 'dot')}
        hooks = ('import sys, subprocess, numpy as np, pyarrow.parquet as pq', common['METRIC_BOOTSTRAP'],
                 'from rdkit import Chem', *snippets.values())
        constants.update({name: getattr(base, name) for name in (
            'TRAIN_SHA', 'COMPETITION', 'ROLE_SCOPE', 'FIT_QUERY', 'HELD_QUERY', 'BLIND_ROWS', 'BLIND_DATA', 'SEAL',
            'SEED', 'MAX_ALTERNATIVES', 'MAX_REFS', 'META_COLUMNS', 'PEAKS', 'PEAK_FEATURES', 'PAIR_FEATURES',
            'LOCK', 'TOL')})
        constants.update(FT_SCOPE=ft.SCOPE, SEAL_FT=ft.SEAL_FT, PREDICTIONS_FT=ft.PREDICTIONS_FT,
                         QUERY_COLUMNS=ft.QUERY_COLUMNS, NEUTRAL_SHIFT={'[M+H]+': -1.007276})
        refs = {'held': dict(ref=public.HELD_REF, sha256=public.HELD_PIN),
                'ft': dict(ref=FT_REF, sha256=baseline['prediction_seal_sha256']),
                'asset': dict(ref=ASSET_REF, sha256=asset_seal)}
        methods += (base.code_hash, base.source_train, base.chemistry_factory, base.channel, base.is_ft,
                    base.fetch, base.kernel_file, base.read_preparation, peak_asset, existing_ft, verify_runtime)
        if stage == 'blind':
            methods += (base.matches, ft.physical_roster, near_replica, public_bank, score_public, blind_public)
            call = f'blind_public(inputs, out, {refs!r}, {previous!r})'
            outputs = (BLIND, BLIND_SEAL)
        else:
            refs['blind'] = dict(ref=BLIND_REF, sha256=blind_seal)
            methods += (base.read_arrays, base.metrics, ft.combine, check_order, current_contest, grade_public)
            call = f'grade_public(inputs, out, {refs!r}, {previous!r})'
            outputs = (SCORE,)
        mounts = [spec['ref'] for spec in refs.values()]
        competitions, datasets = [base.COMPETITION], [common['WHEEL'] + '/1']
    else:
        raise ValueError('Offline stages require the exact preceding Kaggle seals')

    source = '\n\n'.join((startup, *hooks, '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                          *map(getsource, methods), call)) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(source, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=stage == 'assets', kernel_sources=mounts,
                    competition_sources=competitions, dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{metadata["id"]}/1', outputs=outputs, mounts=mounts,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('assets', 'blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--asset-seal')
    parser.add_argument('--blind-seal')
    parser.add_argument('--owner', choices=(base.OWNER, 'qingyu1232', 'ccjjllt'), default=base.OWNER)
    print(json.dumps(build(**vars(parser.parse_args()))))
