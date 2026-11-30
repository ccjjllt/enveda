"""Audit IQAMDB training-spectrum duplication on private offline Kaggle CPU."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from iqamdb_apex_delta import ADDUCT, REF as ASSETS, ROWS as DELTA_ROWS, RESULT as DELTA_REPORT, TOLERANCE_DA
from iqamdb_gnps_acquire import PROJECTION, SEAL, SOURCE
from li2023_mzvault_coverage import polarity
from msnlib_v8_query_coverage import TRAIN, TRAIN_SHA, digest, mounted


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-iqamdb-train-peak-delta'
DELTA = 'jiyujia/enveda-075-iqamdb-apex-delta/1'
FULL = SOURCE['full'][1]
RESULT = 'iqamdb_train_peak_delta.json'
ROWS = 'iqamdb_train_peak_delta_rows.json'
PEAK_COLUMNS = ('ms2_mzs', 'ms2_normalized_intensities')
INDEX_COLUMNS = ('normalized_smiles', 'ingest_lib', 'adduct', 'ionization_mode', 'precursor_mz')
PRECURSORS = ('selected', 'experimental')
CATEGORIES = ('exact_normalized', 'precision_match', 'projected_copy', 'near_duplicate',
              'different_peaks', 'unusable_training_peaks', 'no_eligible_training_spectrum')


def author_queries(inputs, pins, identify):
    sealed = json.loads(mounted(inputs, ASSETS, SEAL, pins['asset_seal']).read_bytes())
    report = json.loads(mounted(inputs, DELTA, DELTA_REPORT, pins['delta_seal']).read_bytes())
    full = json.loads(mounted(inputs, ASSETS, FULL, pins['full']).read_bytes())
    projected = json.loads(mounted(inputs, ASSETS, PROJECTION, pins['projection']).read_bytes())
    overlap = json.loads(mounted(inputs, DELTA, DELTA_ROWS, pins['delta_rows']).read_bytes())
    if (sealed['status'] != 'sealed' or sealed['artifacts']['full']['sha256'] != pins['full']
            or sealed['artifacts']['rows']['sha256'] != pins['projection'] or len(full) != len(projected)
            or report['status'] != 'audited' or report['source_kernel'] != ASSETS
            or report['source_projection_sha256'] != pins['projection'] or report['rows_sha256'] != pins['delta_rows']
            or report['sources']['official_train']['sha256'] != TRAIN_SHA
            or report['benchmark_labels_read'] is not False or (len(full), len(overlap)) != (317, 292)):
        raise ValueError('The IQAMDB acquisition or APEX coverage lineage changed')
    missing = {row['spectrum_id']: row for row in overlap
               if not any(row['evidence'][bank]['normalized_identity_seen'] for bank in ('A', 'B'))}
    queries = {}
    for row in projected:
        sid = row['spectrum_id']
        if sid not in missing:
            continue
        previous = missing[sid]
        identity = identify(row['smiles'])
        index = row['spectrum_index']
        raw = full[index]
        precursors = {role: row[f'precursor_mz_{role}'] for role in PRECURSORS}
        if (identity is None or json.loads(json.dumps(identity)) != previous['official_identity']
                or raw['metadata']['SPECTRUMID'] != sid or len(raw['peaks']) != row['peak_count']
                or row['recorded_adduct'] != ADDUCT or row['recorded_ion_mode'] != 'Positive'
                or any(previous[f'{role}_precursor_mz'] != value for role, value in precursors.items())
                or not previous['evidence']['official_train']['normalized_identity_seen']):
            raise ValueError(f'Frozen public spectrum metadata differs: {sid}')
        pair = normalize(*np.asarray(raw['peaks'], dtype=float).T)
        if pair is None:
            raise ValueError(f'Frozen public spectrum has no signal: {sid}')
        queries[sid] = dict(identity=identity, precursors=precursors, pair=pair,
                            near={role: near_peaks(*pair, value) for role, value in precursors.items()},
                            reported_peak_pairs=row['peak_count'], training_identity_sources=
                            previous['evidence']['official_train']['matched_identity_source_values'])
    if len(queries) != 256 or len({q['identity'] for q in queries.values()}) != 244:
        raise ValueError('Require the fixed 256 APEX-increment IQAMDB spectra and 244 official identities')
    return queries


def match_type(query, reference, role, train_precursor):
    if reference is None:
        return 'unusable_training_peaks'
    x, y = query['pair']
    rx, ry = reference
    if np.array_equal(x, rx) and np.array_equal(y, ry):
        return 'exact_normalized'

    def precision(a, b, c, d):
        return (len(a) == len(c) and len(a) > 0 and np.max(np.abs(a - c)) <= .0012
                and np.max(np.abs(b - d)) <= .00015)

    if precision(x, y, rx, ry):
        return 'precision_match'
    left, right = y >= .01 - 2e-8, ry >= .01 - 2e-8
    if (precision(x[left], y[left], rx, ry) or precision(x, y, rx[right], ry[right])
            or precision(x[left], y[left], rx[right], ry[right])):
        return 'projected_copy'
    candidate = near_peaks(rx, ry, train_precursor)
    if near_duplicate(query['near'][role], candidate):
        return 'near_duplicate'
    if min(len(candidate[0]), len(query['near'][role][0])) < 3:
        return 'unusable_training_peaks'
    return 'different_peaks'


def train_comparisons(path, queries, identify):
    from rdkit import Chem
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path)
    if table.metadata.num_rows != 2_539_608 or not set((*INDEX_COLUMNS, *PEAK_COLUMNS)) <= set(table.schema_arrow.names):
        raise ValueError('Expected the same pinned official train table schema and row census')
    by_identity = defaultdict(list)
    for sid, row in queries.items():
        by_identity[row['identity']].append(sid)
    heavy = {key[1] for key in by_identity}
    centers = np.array(sorted({value for row in queries.values() for value in row['precursors'].values()}))
    evidence = {sid: {role: {} for role in (*PRECURSORS, 'either')} for sid in queries}
    rank = {name: i for i, name in enumerate(CATEGORIES)}
    counts = Counter(training_rows=table.metadata.num_rows, training_row_groups=table.num_row_groups)

    @lru_cache(maxsize=65536)
    def target_key(literal):
        mol = Chem.MolFromSmiles(literal) if literal else None
        if mol is None:
            return None
        composition = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))
        return identify(literal) if composition in heavy else None

    def record(sid, role, source, category, group, offset, delta):
        bucket = evidence[sid][role].setdefault(source, dict(counts=Counter(), best=None))
        bucket['counts'][category] += 1
        previous = bucket['best']
        if previous is None or (rank[category], delta) < (rank[previous['category']], previous['abs_precursor_delta_da']):
            bucket['best'] = dict(category=category, row_group=group, row_in_group=offset, abs_precursor_delta_da=delta)

    for group in range(table.num_row_groups):
        meta = table.read_row_group(group, columns=list(INDEX_COLUMNS))
        candidates = {}
        mz = meta['precursor_mz'].to_numpy()
        left = np.searchsorted(centers, mz - TOLERANCE_DA)
        right = np.searchsorted(centers, mz + TOLERANCE_DA, side='right')
        selected = np.flatnonzero(left < right)
        counts['rows_in_any_precursor_window'] += len(selected)
        selected_meta = meta.take(pa.array(selected)).to_pylist()
        for offset, row in zip(selected, selected_meta, strict=True):
            if row['adduct'] != ADDUCT or polarity(row['ionization_mode']) != '+':
                continue
            counts['rows_in_window_same_adduct_and_polarity'] += 1
            key = target_key(row['normalized_smiles'])
            if key not in by_identity:
                continue
            mass = float(row['precursor_mz'])
            pairs = []
            for sid in by_identity[key]:
                roles = {role: abs(mass - q_mz) for role, q_mz in queries[sid]['precursors'].items()
                         if abs(mass - q_mz) <= TOLERANCE_DA}
                if roles:
                    pairs.append((sid, roles))
            if pairs:
                candidates[int(offset)] = (row['ingest_lib'] or '<unrecorded>', mass, pairs)
        if not candidates:
            continue

        counts['row_groups_with_training_peaks'] += 1
        counts['training_peak_rows_selected'] += len(candidates)
        offsets = np.array(list(candidates), dtype=np.int64)
        start = 0
        for batch in table.iter_batches(row_groups=[group], columns=list(PEAK_COLUMNS), batch_size=4096):
            end = start + len(batch)
            chosen = offsets[np.searchsorted(offsets, start):np.searchsorted(offsets, end)]
            selected_peaks = batch.take(pa.array(chosen - start)).to_pylist() if len(chosen) else ()
            for offset, raw in zip(chosen, selected_peaks, strict=True):
                spectrum = normalize(raw[PEAK_COLUMNS[0]], raw[PEAK_COLUMNS[1]])
                source, mass, pairs = candidates[int(offset)]
                for sid, roles in pairs:
                    classifications = []
                    for role, delta in roles.items():
                        category = match_type(queries[sid], spectrum, role, mass)
                        record(sid, role, source, category, group, int(offset), delta)
                        classifications.append((rank[category], delta, category))
                    _, delta, category = min(classifications)
                    record(sid, 'either', source, category, group, int(offset), delta)
            if end > offsets[-1]:
                break
            start = end
        if end <= offsets[-1]:
            raise ValueError('The training peak row scan ended before all selected row offsets')
    return evidence, dict(counts)


def run(inputs, out, pins):
    from rdkit import RDLogger

    start = perf_counter()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    queries = author_queries(inputs, pins, identify)
    train = mounted(inputs, TRAIN, 'train.parquet', TRAIN_SHA)
    evidence, counts = train_comparisons(train, queries, identify)
    rank = {name: i for i, name in enumerate(CATEGORIES)}
    summary = {role: dict(best_spectrum_status=Counter(), source_best_spectrum_status=defaultdict(Counter),
                          comparison_pairs_by_source=defaultdict(Counter)) for role in (*PRECURSORS, 'either')}
    rows = []
    for sid, query in sorted(queries.items()):
        statuses = {}
        for role, entries in evidence[sid].items():
            observed = [entry['best']['category'] for entry in entries.values()]
            best = min(observed, key=rank.get, default='no_eligible_training_spectrum')
            statuses[role] = best
            summary[role]['best_spectrum_status'][best] += 1
            for source, entry in entries.items():
                summary[role]['source_best_spectrum_status'][source][entry['best']['category']] += 1
                summary[role]['comparison_pairs_by_source'][source].update(entry['counts'])
        rows.append(dict(spectrum_id=sid, official_identity=query['identity'], reported_adduct=ADDUCT,
                         reported_ion_mode='Positive', selected_precursor_mz=query['precursors']['selected'],
                         experimental_precursor_mz=query['precursors']['experimental'],
                         reported_peak_pairs=query['reported_peak_pairs'],
                         training_identity_sources=query['training_identity_sources'], best_status=statuses,
                         evidence=evidence[sid]))

    out.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    (out / ROWS).write_bytes(raw)
    report = dict(status='audited', role='offline_public_spectrum_training_copy_audit', acquisition_ref=ASSETS,
                  apex_delta_ref=DELTA, inputs_sha256=(*pins.values(), TRAIN_SHA), input_pins=pins,
                  train_sha256=TRAIN_SHA, spectra=len(rows), identities=244, benchmark_labels_read=False,
                  competition_submission=False, rows_sha256=sha256(raw).hexdigest(), rows_bytes=len(raw),
                  train_scan=counts, best_statuses=CATEGORIES, summary=summary,
                  scope=dict(precursor_tolerance_da=TOLERANCE_DA, reference_adduct=ADDUCT,
                             reference_polarity='positive with recorded mode', separate_precursor_roles=PRECURSORS,
                             either='One spectrum-to-training-row count using the stronger qualifying precursor result',
                             full_precision='Sorted positive peaks, base-peak scale, 0.0012 Da and 0.00015 intensity tolerances',
                             projected='Same full-precision tolerances allowing base-peak 1% removal on either or both sides',
                             near='Existing curator rule. Base-peak 1% floor, precursor minus 0.5 Da, up to 80 peaks, '
                                  'sqrt intensity, one-to-one 0.01 Da, cosine at least 0.98 and sufficient pairs',
                             different_peaks='Eligible usable metadata pairing with no defined duplicate match. '
                                             'Peak difference alone does not establish a new laboratory acquisition.'),
                  elapsed_s=round(perf_counter() - start, 3))
    (out / RESULT).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    print(json.dumps({role: values['best_spectrum_status'] for role, values in summary.items()}), flush=True)


def build(out):
    assets = json.loads((REFERENCES / '075-iqamdb-gnps-assets-2026-11-29.json').read_bytes())
    delta = json.loads((REFERENCES / '075-iqamdb-apex-delta-2026-11-29.json').read_bytes())
    if (assets['status'] != 'VERIFIED' or assets['ref'] != ASSETS or delta['status'] != 'VERIFIED' or delta['ref'] != DELTA
            or delta['result']['aggregate']['spectra_with_identity_new_to_apex'] != 256
            or delta['result']['aggregate']['distinct_identities_new_to_apex'] != 244
            or sha256((REFERENCES / delta['rows_file']).read_bytes()).hexdigest() != delta['result']['rows_sha256']):
        raise ValueError('Requires the independently verified 256-spectrum APEX increment cohort')
    pins = dict(asset_seal=assets['seal_sha256'], full=assets['seal']['artifacts']['full']['sha256'],
                projection=assets['seal']['artifacts']['rows']['sha256'], delta_seal=delta['result_sha256'],
                delta_rows=delta['result']['rows_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    identity = run_path(str(HERE.parent / 'virtual_np/c39_request_cache.py'))['identity_function']
    curator = (HERE.parent / 'e180_holdout/curate.py').read_text()
    shared = [ast.get_source_segment(curator, node) for node in ast.parse(curator).body
              if isinstance(node, ast.FunctionDef) and node.name in ('normalize', 'near_peaks', 'near_duplicate')]
    if len(shared) != 3:
        raise ValueError('The frozen project peak matching functions could not be packaged')
    names = ('ADDUCT', 'ASSETS', 'DELTA', 'DELTA_ROWS', 'DELTA_REPORT', 'TOLERANCE_DA', 'SEAL', 'FULL', 'PROJECTION',
             'TRAIN', 'TRAIN_SHA', 'RESULT', 'ROWS', 'PEAK_COLUMNS', 'INDEX_COLUMNS', 'PRECURSORS', 'CATEGORIES')
    header = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import file_digest, sha256\nfrom pathlib import Path\nfrom time import perf_counter\n'
              'import numpy as np\ninputs = Path("/kaggle/input")')
    source = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{name} = {globals()[name]!r}' for name in names),
                         *shared, *(getsource(fn) for fn in (digest, mounted, identity, polarity, author_queries,
                                                            match_type, train_comparisons, run)),
                         f'run(inputs, Path("/kaggle/working"), {pins!r})\n'))
    compile(source, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[TRAIN],
                kernel_sources=[ASSETS, DELTA], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw_meta = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw_meta)
    return dict(ref=meta['id'] + '/1', package=str(out), outputs=[RESULT, ROWS], mounts=meta['kernel_sources'], pins=pins,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw_meta.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
