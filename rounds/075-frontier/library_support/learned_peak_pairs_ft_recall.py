"""Find independent FT library references for the exact sealed held-query roster."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import learned_peak_pairs as base


HERE = Path(__file__).resolve().parent
SLUG = f'{base.SLUG}-held-ft-recall'
BLIND_REF = f'{base.OWNER}/{base.SLUG}-prep-blind/{base.PREPARATION_VERSION}'
PREDICTIONS_FT = 'peak_pairs_ft_candidates.json'
SEAL_FT = 'peak_pairs_ft_candidates_seal.json'
RESULT_FT = 'peak_pairs_ft_result.json'
VIEWS = ('standard', 'strict')
QUERY_COLUMNS = ('ingest_lib', 'instrument_type', 'adduct', 'precursor_mz', *base.SCANS_COLUMNS)
SCOPE = (
    'Freeze the 1335 source-held FT query spectra. Search FT references only from the original five bank '
    'sources under the existing adduct, mass, four-reference and 25-slot rules. Require separate source and '
    'raw scan. Reject the original copy criterion. The sensitivity arm additionally removes core cosine '
    'at least .95 with at least .7 of the smaller core aligned. Score filling empty lists and a 25-slot '
    'union with original non-FT candidates, preserving the original entire slate when cosine is at least .90. '
    'The union can use up to eight references per identity across the separate device banks. '
    'Interpret as source-held retrieval of known structures.'
)


def best_ft(query, hypotheses, measured, query_offset, census):
    best = {view: [] for view in VIEWS}
    for candidate, refs in hypotheses.items():
        scores = {view: [] for view in VIEWS}
        for _, offset, _, _, _ in refs:
            if offset == query_offset:
                raise ValueError('The held scan was included in its candidate reference bank')
            ref = measured[offset]
            if ref is None or copy(query, ref):
                census['unusable_or_original_copy'] += 1
                continue
            aligned = matches(query, ref)
            if len(aligned) < 4:
                census['under_original_match_minimum'] += 1
                continue
            record = (sum(v[0] for v in aligned), offset)
            scores['standard'].append(record)
            similarity, count = dot(query, ref, core=True)
            if similarity < .95 or count < .70 * min(len(query[2]), len(ref[2])):
                scores['strict'].append(record)
            else:
                census['extra_near_copies_removed'] += 1
        for view, entries in scores.items():
            if entries:
                score, offset = max(entries, key=lambda x: (x[0], -x[1]))
                best[view].append((candidate, score, offset))
    return {view: sorted(records, key=lambda item: (-item[1], item[0]))[:MAX_ALTERNATIVES]
            for view, records in best.items()}


def physical_roster(train, held):
    scans = fetch(train, {row['offset'] for row in held.values()}, QUERY_COLUMNS)
    roster = {}
    for mid, row in held.items():
        scan = scans[row['offset']]
        device = channel(scan)
        spectrum = peaks(scan, True)
        if (device is None or device[0] != row['source'] or spectrum is None
                or mid != code_hash('anonymous-query/' + str(SEED) + '/' + str(row['offset']))[:24]):
            raise ValueError('The official scan does not match the sealed anonymous FT query')
        roster[mid] = (scan, spectrum)
    return roster


def blind_ft(inputs, out, spec):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the pinned metric RDKit')
    held, _, seal = read_preparation(inputs, spec, 'blind')
    if seal['label_columns'] or len(held) != 1335:
        raise ValueError('Unexpected frozen blind query roster')
    train = pq.ParquetFile(source_train(inputs))
    roster = physical_roster(train, held)
    bank, census = library_index(train, {mid: r[0] for mid, r in roster.items()}, 'blind', chemistry_factory(),
                                 ft_blind=True)
    masses = {offset: mass for by_id in bank.values() for refs in by_id.values()
              for _, offset, mass, _, _ in refs}
    raw = fetch(train, set(masses), SCANS_COLUMNS)
    ref_peaks = {offset: peaks(dict(row, precursor_mz=masses[offset]), False) for offset, row in raw.items()}
    predictions = {}
    for mid, row in held.items():
        predictions[mid] = best_ft(roster[mid][1], bank.get(mid, {}), ref_peaks, row['offset'], census)
    value = dict(status='sealed', scope=SCOPE, reference_bank=dict(sorted(census.items())), blind=spec,
                 source_sha256=TRAIN_SHA, queries=len(held), outputs={PREDICTIONS_FT: emit(out/PREDICTIONS_FT, predictions)},
                 competition_submission=False, label_columns=[])
    emit(out / SEAL_FT, value)
    print(json.dumps(value, allow_nan=False), flush=True)


def combine(stock, cosine, candidates):
    if stock and cosine[0] >= LOCK:
        return stock
    merged = dict(zip(stock, cosine, strict=True))
    for identity, score, _ in candidates:
        merged[identity] = max(merged.get(identity, -1.0), score)
    return sorted(merged, key=merged.__getitem__, reverse=True)[:MAX_ALTERNATIVES]


def grade_ft(inputs, out, base_spec, prediction_spec):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the pinned metric RDKit')
    blind, data, seal = read_preparation(inputs, base_spec, 'blind')
    path = pin(kernel_file(inputs, prediction_spec['ref'], SEAL_FT), prediction_spec['sha256'])
    ft_seal = json.loads(path.read_bytes())
    if (ft_seal['status'] != 'sealed' or ft_seal['blind'] != base_spec or ft_seal['scope'] != SCOPE
            or ft_seal['source_sha256'] != TRAIN_SHA or ft_seal['label_columns']
            or ft_seal['competition_submission'] is not False or ft_seal['queries'] != len(blind)):
        raise ValueError('FT prediction provenance mismatches the official held roster')
    ft = json.loads(pin(path.with_name(PREDICTIONS_FT), ft_seal['outputs'][PREDICTIONS_FT]).read_bytes())
    if ft.keys() != blind.keys():
        raise ValueError('The same-FT prediction omitted a held query')
    train = pq.ParquetFile(source_train(inputs))
    offsets = {r['offset'] for r in blind.values()} | {r[2] for v in ft.values() for arm in v.values() for r in arm}
    raw = fetch(train, offsets, META_COLUMNS)
    view = read_arrays(data, seal['coverage']['spectra_pairs'], ('real', 'wrong', 'zero'))['real'][2]
    describe = chemistry_factory()
    rescues = []
    for mid, original in blind.items():
        row = raw[original['offset']]
        truth, scaffold, held, _, _ = describe(row['normalized_smiles'])
        device = channel(row)
        if (not held or scaffold != original['scaffold'] or device is None or device[0] != original['source']
                or mid != code_hash('anonymous-query/' + str(SEED) + '/' + str(original['offset']))[:24]):
            raise ValueError('The detached identity must bind the exact held query scan')
        stock = original['candidate_ids']
        cosine = view[original['start']:original['start'] + original['size'], 0].tolist()
        if len(stock) != len(cosine) or len(set(stock)) != len(stock) or cosine != sorted(cosine, reverse=True):
            raise ValueError('Sealed non-FT ranking could not be reproduced')
        if set(ft[mid]) != set(VIEWS):
            raise ValueError('An FT sensitivity arm was omitted')
        orders = dict(stock=stock)
        for arm, candidates in ft[mid].items():
            identities = [r[0] for r in candidates]
            if len(set(identities)) != len(identities) or len(identities) > MAX_ALTERNATIVES:
                raise ValueError('FT candidate count differs from the frozen budget')
            for identity, score, offset in candidates:
                source = raw[offset]
                reference = describe(source['normalized_smiles'])
                if not (isfinite(score) and 0 <= score <= 1.000001 and offset != original['offset']
                        and source['ingest_lib'] in BANK_SOURCES and norm(source['ingest_lib']) != device[0]
                        and is_ft(norm(source['instrument_type'])) and reference[0] == identity and reference[2]
                        and source['adduct'] == row['adduct']
                        and abs(reference[4] - row['precursor_mz'] - NEUTRAL_SHIFT[row['adduct']])
                        <= max(.003, reference[4] * 1e-5)):
                    raise ValueError('Unverified FT reference source, scan or identity in the prediction')
            orders[f'ft_only_{arm}'] = identities
            orders[f'empty_rescue_{arm}'] = stock or identities
            orders[f'union_{arm}'] = combine(stock, cosine, candidates)
        ranks = {arm: slate.index(truth) + 1 if truth in slate else 0 for arm, slate in orders.items()}
        rescues.append(dict(scaffold=scaffold, source=original['source'], empty=not stock, **ranks))
    samples = {'overall': rescues, 'stock_empty': [r for r in rescues if r['empty']]}
    samples.update({s: [r for r in rescues if r['source'] == s] for s in HELD_QUERY})
    arms = ('stock', *(f'{a}_{v}' for a in ('ft_only', 'empty_rescue', 'union') for v in VIEWS))
    results = {k: {a: metrics(rows, a, 'stock') for a in arms} for k, rows in samples.items()}
    if (len(rescues), len(samples['stock_empty']), results['overall']['stock']['top25']) != (1335, 873, 251):
        raise ValueError('Unable to reproduce the previously verified starting library ceiling')
    report = dict(status='verified', scope=SCOPE, source_sha256=TRAIN_SHA, blind=base_spec, prediction=prediction_spec,
                  reference_bank=ft_seal['reference_bank'], results=results, competition_submission=False)
    emit(out / RESULT_FT, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def build(stage, out, seal, prediction_seal=None):
    pins = [seal] if stage == 'blind' else [seal, prediction_seal]
    if any(not re.fullmatch('[0-9a-f]{64}', v or '') for v in pins):
        raise ValueError('Expected the exact preceding SHA-256 seals')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    native = (HERE / 'run.py').read_text()
    methods = {n.name: ast.get_source_segment(native, n) for n in ast.parse(native).body
               if isinstance(n, ast.FunctionDef) and n.name in ('norm', 'peaks', 'dot', 'copy')}
    values = {n: getattr(base, n) for n in ('TRAIN_SHA', 'COMPETITION', 'ROLE_SCOPE', 'BLIND_ROWS', 'BLIND_DATA',
              'SEAL', 'FIT_QUERY', 'HELD_QUERY', 'MAX_ALTERNATIVES', 'MAX_REFS', 'BANK_SOURCES', 'ADDUCTS',
              'META_COLUMNS', 'SCANS_COLUMNS', 'SEED', 'PEAKS', 'PEAK_FEATURES', 'PAIR_FEATURES', 'LOCK', 'TOL')}
    values.update({n: globals()[n] for n in ('PREDICTIONS_FT', 'SEAL_FT', 'RESULT_FT', 'VIEWS', 'QUERY_COLUMNS', 'SCOPE')})
    refs = [BLIND_REF]
    spec = dict(ref=BLIND_REF, sha256=seal)
    if stage == 'blind':
        funcs = (base.library_index, base.matches, best_ft, physical_roster, blind_ft)
        call = f'blind_ft(inputs, out, {spec!r})'
    else:
        refs.append(f'{base.OWNER}/{SLUG}-blind/1')
        funcs = (base.read_arrays, base.metrics, combine, grade_ft)
        call = f'grade_ft(inputs, out, {spec!r}, {dict(ref=refs[-1], sha256=prediction_seal)!r})'
    startup = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
               "import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    source = '\n\n'.join((startup, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem',
                          'NEUTRAL_SHIFT={"[M+H]+":-1.007276,"[M-H]-":1.007276}',
                          '\n'.join(f'{k} = {v!r}' for k, v in values.items()), *methods.values(),
                          *map(getsource, (base.file_sha, base.pin, base.emit, base.source_train, base.code_hash,
                                          base.chemistry_factory, base.channel, base.is_ft, base.fetch, base.kernel_file,
                                          base.read_preparation, *funcs)), call)) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(source, slug, 'exec')
    metadata = dict(id=f'{base.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=refs,
                    competition_sources=[base.COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{metadata["id"]}/1', source_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=refs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--seal', required=True)
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
