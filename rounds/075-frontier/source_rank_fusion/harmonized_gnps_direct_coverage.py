"""Measure fully provenance-qualified GNPS reference reachability on frozen terminal slates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as casmi
import mb110_v80_deep_c34_score as massbank
import timstof_np_v2_e18096 as e180
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-harmonized-gnps-direct-coverage'
ASSET_META = 'harmonized_gnps_direct_metadata.parquet'
ASSET_SEAL = 'harmonized_gnps_direct_assets_seal.json'
RESULT = 'harmonized_gnps_direct_coverage.json'
TRAIN = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
LIBRARIES = (
    ('taeyangg4/casmi26-extlib-gnps-full/1', 'ext_meta.parquet', 'normalized_smiles',
     '617e14729dfb7eeca9ea4c4f27d4d7616b280d218ea281ba139ec09bbeb04de6'),
    ('samartalwar/casmi-2026-spectral-library-massbankharmonized/1', 'spectra.parquet', 'smiles',
     '6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477'),
)
COUNTS = {'mb110': 110, 'casmi2022': 42, 'e18096': 96}
POLICY = ('On frozen real-query terminal slates, count direct GNPS standards only when a confirmed source can be '
          'distinguished from the panel source, the metric structure is exactly correct, the reported adduct agrees, '
          'and the measured precursor difference is at most 10 ppm. Conservatively block novelty for any existing '
          'same-identity, mass-concordant training or APEX row with an unknown adduct. The oracle assumes each '
          'qualified truth with a rank other than one reaches first and leaves every original true head in place. '
          'All matched-reference and rank calculations stay on Kaggle. Peaks and candidate predictions are unmeasured.')


def find(ref, name, pin):
    slug = ref.split('/')[1] if '/' in ref else ref
    path, = {p.resolve() for p in inputs.rglob(name) if slug.lower() in {s.lower() for s in p.parts}}
    if digest(path) != pin:
        raise ValueError(f'The pinned {name} in {ref} changed')
    return path


def read_queries(path):
    import pyarrow.parquet as pq

    queries = defaultdict(list)
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz']
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
        for row in batch.to_pylist():
            queries[row['molecule_id']].append(row)
    return dict(queries)


def csv_columns(path, selected):
    with path.open(newline='') as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or 'molecule_id' not in rows.fieldnames or selected not in rows.fieldnames:
            raise ValueError(f'Unexpected schema in {path.name}')
        values = {}
        for row in rows:
            mid = row['molecule_id']
            if not mid or mid in values:
                raise ValueError(f'Duplicate or missing query ID in {path.name}')
            values[mid] = row[selected]
    return values


def stock_rank(target, slate, identify):
    keys = list(map(identify, slate.split(';')))
    if not target or not 1 <= len(keys) <= 25:
        raise ValueError('Frozen terminal candidate budget or independent truth is invalid')
    return next((rank for rank, key in enumerate(keys, 1) if key == target), 0)


def mb_cases(spec, identify):
    import pyarrow.parquet as pq

    labels = pq.ParquetFile(find(spec['label_ref'], 'labels.parquet', spec['label_sha']))
    rows = labels.read(columns=['molecule_id', 'candidate_id', 'truth_smiles']).to_pylist()
    queries = read_queries(find(spec['label_ref'], 'pipeline_queries.parquet', spec['query_sha']))
    stock = csv_columns(find(spec['stock_ref'], 'koushik_stock.csv', spec['stock_sha']), 'smiles')
    truth = {row['molecule_id']: row for row in rows}
    control = spec['stock_ranks']
    if (len(truth) != len(rows) or truth.keys() != queries.keys() or truth.keys() != stock.keys()
            or truth.keys() != control.keys() or sum(map(len, queries.values())) != 170):
        raise ValueError('MassBank truth, acquisitions and terminal rosters differ')
    cases = {}
    for mid, row in truth.items():
        identity = identify(row['truth_smiles'])
        origins = {scan['spectrum_id'].split('-', 2)[1] for scan in queries[mid]
                   if scan['spectrum_id'].startswith('MSBNK-')}
        rank, provider, _ = control[mid]
        if origins != {provider} or not identity or identity[0] != row['candidate_id'] or (
                stock_rank(identity, stock[mid], identify) != rank):
            raise ValueError('MassBank identity, collection origin or terminal rank changed')
        cases[mid] = (identity, rank, queries[mid], ('massbank', provider))
    return cases


def casmi_cases(spec, identify):
    path = find(spec['exposure_ref'], spec['exposure_file'], spec['exposure_sha'])
    eligible = json.loads(path.read_bytes())['eligible_ids']
    if eligible['sha256'] != spec['eligible_sha']:
        raise ValueError('The independent CASMI eligibility set changed')
    selected = json.loads(find(spec['exposure_ref'], eligible['file'], spec['eligible_sha']).read_bytes())
    grades = csv_columns(find(spec['grade_ref'], spec['rank_file'], spec['rank_sha']), 'v4')
    labels = csv_columns(find(spec['label_ref'], spec['label_file'], spec['label_sha']), 'truth_smiles')
    queries = read_queries(find(spec['query_ref'], 'test.parquet', spec['query_sha']))
    stock = csv_columns(find(spec['stock_ref'], 'casmi2022_v4.csv', spec['stock_sha']), 'smiles')
    if (set(selected) != grades.keys() or len(selected) != len(grades) or labels.keys() != queries.keys()
            or labels.keys() != stock.keys() or not set(selected) <= labels.keys()):
        raise ValueError('CASMI terminal rank or held roster differs')
    cases = {}
    for mid in selected:
        identity, rank = identify(labels[mid]), int(grades[mid])
        if stock_rank(identity, stock[mid], identify) != rank:
            raise ValueError('CASMI original terminal rank differs from independent grade')
        cases[mid] = (identity, rank, queries[mid], ('casmi2022', 'casmi22', 'MSV000089239'))
    return cases


def e180_cases(spec, identify):
    import pyarrow.parquet as pq

    source = find(spec['label_ref'], 'e180_fresh_d3_panel.parquet', spec['label_sha'])
    label_rows = pq.ParquetFile(source).read(columns=['query', 'cohort_order', 'selected_compact_row', 'raw_key']).to_pylist()
    compact_path = find(spec['compact_ref'], 'e180_not_in_train.parquet', spec['compact_sha'])
    compact = pq.ParquetFile(compact_path).read(columns=['smiles', 'ik14']).to_pylist()
    labels = {}
    for offset, row in enumerate(sorted(label_rows, key=lambda item: item['cohort_order']), 1):
        origin = compact[row['selected_compact_row']]
        identity = identify(origin['smiles'])
        if not identity or identity[0] != row['query'] or origin['ik14'] != row['raw_key']:
            raise ValueError('The detached E18096 source identity differs')
        labels[f'E96_{offset:04d}'] = identity
    queries = read_queries(find(spec['query_ref'], 'test.parquet', spec['query_sha']))
    ranks = csv_columns(find(spec['grade_ref'], spec['rank_file'], spec['rank_sha']), 'terminal')
    stock = csv_columns(find(spec['stock_ref'], 'koushik_stock.csv', spec['stock_sha']), 'smiles')
    if (labels.keys() != queries.keys() or labels.keys() != ranks.keys() or labels.keys() != stock.keys()
            or sum(map(len, queries.values())) != 241):
        raise ValueError('E18096 truth qualification or original terminal roster changed')
    cases = {}
    for mid, identity in labels.items():
        rank = int(ranks[mid])
        if stock_rank(identity, stock[mid], identify) != rank:
            raise ValueError('E18096 original terminal rank differs from independent grade')
        cases[mid] = (identity, rank, queries[mid], ('enveda', 'enveda-180', 'e180'))
    return cases


def adduct(value):
    if not isinstance(value, str):
        return None
    token = re.sub(r'\s+', '', value).replace('−', '-').replace(']+1', ']+').replace(']-1', ']-')
    token = re.sub(r'\]1([+-])$', r']\1', token)
    return token if re.fullmatch(r'\[\d*M(?:[+-][A-Za-z0-9]+)+\]\d*[+-]', token) else None


def number(value):
    try:
        mass = float(value)
    except (TypeError, ValueError):
        return None
    return mass if isfinite(mass) and mass > 0 else None


def comparable_origin(row, blocked):
    accession = row['source_study']
    raw = ' '.join(value for field in ('source_study', 'source_usi', 'source_dataset_accession', 'source_file', 'source_pi',
                                      'source_submitter', 'source_pubmed', 'source_compound_name', 'source_data_collector')
                   if isinstance((value := row.get(field)), str))
    squashed = re.sub(r'[^a-z0-9]', '', raw.lower())
    if any(re.sub(r'[^a-z0-9]', '', tag.lower()) in squashed for tag in blocked):
        return 'same_holdout'
    # A GNPS library accession or depositor name is not the original acquisition study.
    if not isinstance(accession, str) or not re.fullmatch(r'(?i)(?:MSV\d{9}|PXD\d{6}|MTBLS\d+|ST\d{6})', accession):
        return 'unknown'
    return 'independent_study'


def index_cases(panels):
    keys, records = {}, []
    for name, cases in panels.items():
        if len(cases) != COUNTS[name]:
            raise ValueError(f'Unexpected complete panel size for {name}')
        for mid, (identity, rank, scans, blocked) in cases.items():
            key = name, mid
            keys[key] = dict(rank=rank, eligible=False)
            for scan in scans:
                mass, ion = number(scan['precursor_mz']), adduct(scan['adduct'])
                if mass is not None and ion is not None:
                    records.append((mass, key, ion, identity, blocked))
                    keys[key]['eligible'] = True
    records.sort(key=lambda row: row[0])
    return keys, records, [row[0] for row in records]


def accumulate(table, index, identify, counters, *, bank, smiles_field, direct=False):
    from bisect import bisect_left, bisect_right

    records, masses = index
    fields = [smiles_field, 'precursor_mz']
    ion_field = next((key for key in table.schema_arrow.names if key.casefold() in ('adduct', 'precursor_type')), None)
    if ion_field:
        fields.append(ion_field)
    if direct:
        fields.extend(('source_record_id', 'source_study', 'source_dataset_accession', 'source_library', 'library_class', 'license'))
        fields.extend(name for name in ('source_file', 'source_usi', 'source_pi', 'source_submitter', 'source_pubmed',
                                        'source_compound_name', 'source_data_collector') if name in table.schema_arrow.names)
        if not ion_field:
            raise ValueError('Direct GNPS references require explicit adducts')
    for batch in table.iter_batches(columns=fields, batch_size=32768):
        for row in batch.to_pylist():
            mass = number(row['precursor_mz'])
            if mass is None:
                continue
            lo, hi = bisect_left(masses, mass / 1.00001), bisect_right(masses, mass / .99999)
            if lo == hi:
                continue
            identity = identify(row[smiles_field])
            ion = adduct(row.get(ion_field))
            if identity is None:
                continue
            if direct and (not re.fullmatch(r'CCMSLIB\d+', row['source_record_id'] or '')
                           or str(row['library_class']) != '1'
                           or not re.fullmatch(r'(?i)CC0(?:[- ]1\.0)?(?: Universal)?', str(row['license']))
                           or not row['source_library']):
                raise ValueError('Direct GNPS asset lost standards, license or accession provenance')
            for _, key, target_ion, target_identity, blocked in records[lo:hi]:
                if identity != target_identity:
                    continue
                if ion is None and not direct:
                    counters[key].add(bank + '_adduct_unknown')
                elif ion == target_ion:
                    if direct:
                        counters[key].add(comparable_origin(row, blocked))
                    else:
                        counters[key].add(bank + '_same_adduct')


def direct_asset(spec):
    import pyarrow.parquet as pq

    seal = json.loads(find(spec['ref'], spec['seal_file'], spec['seal_sha']).read_bytes())
    if (seal['status'] != 'sealed' or seal['competition_submission'] is not False
            or seal.get('peak_arrays_exported', seal.get('peaks_exported')) is not False
            or seal.get('competition_inputs') is not False):
        raise ValueError('The GNPS asset is not a sealed public-only metadata export')
    artifact = seal['output']
    if artifact['file'] != ASSET_META:
        raise ValueError('The sealed direct GNPS export points to an unexpected file')
    table = pq.ParquetFile(find(spec['ref'], ASSET_META, artifact['sha256']))
    columns = set(table.schema_arrow.names)
    required = {'source_record_id', 'source_library', 'source_smiles', 'precursor_mz', 'adduct',
                'source_study', 'source_dataset_accession', 'library_class', 'license'}
    if table.metadata.num_rows != artifact['rows'] or not required <= columns:
        raise ValueError('The direct GNPS schema or documented study provenance differs')
    return table


def summarize(keys, counters, names):
    from math import fsum

    stock, changes, totals = [], [], Counter()
    for key, row in keys.items():
        if key[0] not in names:
            continue
        flags = counters[key]
        rank = row['rank']
        if type(rank) is not int or not 0 <= rank <= 25:
            raise ValueError('Original rank is not a valid MRR@25 rank')
        baseline = 1 / rank if rank else 0
        stock.append(baseline)
        totals['query_has_reported_adduct_and_precursor'] += row['eligible']
        totals['reference_overlap_provenance_unknown'] += 'unknown' in flags
        totals['same_holdout_study_excluded'] += 'same_holdout' in flags
        old_confirmed = any(flag.endswith('_same_adduct') for flag in flags)
        old_possible = any(flag.endswith('_adduct_unknown') for flag in flags)
        totals['old_reference_same_adduct'] += old_confirmed
        totals['old_reference_unknown_adduct'] += old_possible
        totals['new_independent_reference_before_old_overlap'] += 'independent_study' in flags
        novel = 'independent_study' in flags and not (old_confirmed or old_possible)
        totals['qualified_new_reference'] += novel
        totals['new_reference_original_miss'] += novel and not rank
        totals['new_reference_original_ranks_2_to_25'] += novel and rank > 1
        totals['new_reference_original_truth_first'] += novel and rank == 1
        totals['original_truth_first_protected'] += rank == 1
        changes.append(1 - baseline if novel else 0)
    base, ceiling = fsum(stock) / len(stock), fsum(changes) / len(stock)
    return dict(cases=len(stock), counts=dict(totals), stock_mrr25=base, theoretical_delta_mrr25_upper=ceiling,
                theoretical_mrr25_upper=base + ceiling, reciprocal_rank_points_upper=fsum(changes))


def audit(out, spec, public):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    panels = {name: method(spec[name], identify)
              for name, method in (('mb110', mb_cases), ('casmi2022', casmi_cases), ('e18096', e180_cases))}
    keys, records, masses = index_cases(panels)
    counters = defaultdict(set)
    table = direct_asset(public)
    accumulate(table, (records, masses), identify, counters, bank='direct_gnps', smiles_field='source_smiles', direct=True)
    train = pq.ParquetFile(find(TRAIN, 'train.parquet', TRAIN_SHA))
    accumulate(train, (records, masses), identify, counters, bank='competition_train', smiles_field='normalized_smiles')
    for number, (ref, filename, smiles, pin) in enumerate(LIBRARIES, 1):
        table = pq.ParquetFile(find(ref, filename, pin))
        accumulate(table, (records, masses), identify, counters, bank=f'apex_{number}', smiles_field=smiles)
    results = {name: summarize(keys, counters, {name}) for name in panels}
    results['all'] = summarize(keys, counters, panels.keys())
    pins = {name: {key: value for key, value in panel.items() if key != 'stock_ranks'}
            for name, panel in spec.items()}
    result = dict(status='audited', cases=len(keys), groups=results, public_asset=public, archive_pins=pins,
                  reference_release_pins=[(row[0], row[3]) for row in LIBRARIES], train_sha256=TRAIN_SHA,
                  policy=POLICY, competition_submission=False, peak_arrays_exported=False,
                  individual_rows_exported=False, new_model_requests=0)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, asset_ref, asset_seal, asset_seal_file):
    if (re.fullmatch(r'[a-z0-9_-]+/[a-z0-9-]+/[1-9][0-9]*', asset_ref) is None
            or re.fullmatch(r'[a-f0-9]{64}', asset_seal) is None
            or Path(asset_seal_file).name != asset_seal_file):
        raise ValueError('Supply the upstream exact GNPS ref, seal filename and hash')
    ca = json.loads((REFS / '075-casmi2022-v4-missing-ce-2026-11-29.json').read_text())
    ep = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_text())['stages']['grade']
    bridge = json.loads((REFS / '075-e18096-v80-source-held-2026-11-30.json').read_text())['stages']['bridge']
    if (ca['status'] != 'VERIFIED' or ep['status'] != 'VERIFIED' or ep['result']['cases'] != COUNTS['e18096']
            or bridge['status'] != 'VERIFIED' or bridge['seal']['labels_exported'] is not False):
        raise ValueError('The existing independent terminal grade receipts must already be verified')
    archive = ep['result']['archive']
    spec = dict(
        mb110=dict(label_ref=massbank.LABEL_REF, label_sha=massbank.LABEL_PIN, query_sha=massbank.QUERIES_PIN,
                   stock_ref=massbank.BASE_REF, stock_sha=massbank.BASE_STOCK_PIN, stock_ranks=massbank.frozen_control()),
        casmi2022=dict(grade_ref=ca['grade_ref'], rank_file=casmi.RANKS_FILE, rank_sha=ca['result']['ranks_sha256'],
                       exposure_ref=ca['exposure_ref'], exposure_file=casmi.EXPOSURE_FILE, exposure_sha=ca['exposure_sha256'],
                       eligible_sha=ca['result']['eligible_ids_sha256'], label_ref=casmi.LABEL_REF, label_file=casmi.LABEL_FILE,
                       label_sha=casmi.LABEL_PIN, query_ref=casmi.BLIND_REF, query_sha=casmi.QUERY_PIN,
                       stock_ref=ca['predict_ref'], stock_sha=ca['prediction']['hashes']['casmi2022_v4.csv']),
        e18096=dict(grade_ref=ep['ref'], rank_file='e18096_v80_native_stage_ranks.csv', rank_sha=ep['result']['rows_sha256'],
                    label_ref=e180.PANEL, label_sha=archive['label_inputs']['e180_fresh_d3_panel.parquet'],
                    compact_ref=e180.COMPACT, compact_sha=e180.PINS['compact'], query_ref=bridge['ref'],
                    query_sha=archive['query_sha256'], stock_ref=archive['ref'], stock_sha=archive['stage_files']['koushik_stock.csv']),
    )
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('ASSET_META', 'RESULT', 'COUNTS', 'TRAIN', 'TRAIN_SHA', 'LIBRARIES', 'POLICY')}
    helpers = (functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)))
    procedures = (find, read_queries, csv_columns, stock_rank, mb_cases, casmi_cases, e180_cases, adduct, number,
                  comparable_origin, index_cases, accumulate, direct_asset, summarize, audit)
    start = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
             'from functools import lru_cache\nfrom hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
             'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    public = dict(ref=asset_ref, seal_sha=asset_seal, seal_file=asset_seal_file)
    runtime = '\n\n'.join((start, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()), *helpers,
                           *map(getsource, procedures), f'audit(out,{spec!r},{public!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    sources = [asset_ref, massbank.LABEL_REF, massbank.BASE_REF, casmi.BLIND_REF, casmi.LABEL_REF, ca['exposure_ref'],
               ca['predict_ref'], ca['grade_ref'], e180.PANEL, bridge['ref'], ep['ref'], archive['ref']]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[TRAIN],
                kernel_sources=list(dict.fromkeys(sources)), dataset_sources=[common['WHEEL'] + '/1',
                e180.COMPACT, *(row[0] for row in LIBRARIES)], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=[RESULT],
                         labels_in_detached_oracle=True, peak_arrays_exported=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--asset-ref', required=True)
    cli.add_argument('--asset-seal', required=True)
    cli.add_argument('--asset-seal-file', default=ASSET_SEAL)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
