"""Package the C41 acquisition-domain census of released natural-product training metadata."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from class1_v80_c41_precedence_probe import energy_shape
from pluskal_v80_acquisition_archive import write_package
from production_v80_archived_pooled_head import PHYSICAL_FIELDS
from production_v80_c41_precedence import DOMAIN, ENERGIES
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-np-c41-acquisition-coverage'
SOURCE = 'enveda-np-examples'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
RESULT = 'np_c41_acquisition_coverage.json'
SOURCES_SCANS = 1184
METADATA_FIELDS = tuple((key, field) for key, field in PHYSICAL_FIELDS if key not in ('mz', 'it', 'prec'))
RANGE_SHAPES = ('scalar_20_40_60_ev', 'stepped_or_range_ev')


def summarize(groups):
    counts = Counter()
    reasons, strict_distinct, scan_shapes = Counter(), Counter(), Counter()
    range_shapes = set(RANGE_SHAPES)
    for entries in groups.values():
        scans = [scan for _, scan in entries]
        shape_list = [energy_shape(scan) for scan in scans]
        scan_shapes.update(shape_list)
        shapes = set(shape_list)
        instrument = all(scan['instrument'] == DOMAIN[0] for scan in scans)
        adduct = all(scan['adduct'] == DOMAIN[1] and scan['mode'] == DOMAIN[2] for scan in scans)
        strict = in_c41_domain(entries)
        range_only = (instrument and adduct and 'stepped_or_range_ev' in shapes and shapes <= range_shapes)
        distinct = len({native_key(scan)[1] for scan in scans}) if strict else 0
        reasons['instrument_outside_domain' if not instrument else
                'adduct_or_polarity_outside_domain' if not adduct else
                'mixed_energy_shapes' if len(shapes) > 1 else next(iter(shapes))] += 1
        counts.update(groups=1, scans=len(scans), strict_acquisition=int(strict),
                      strict_scans=len(scans) if strict else 0,
                      strict_single_distinct_ev=int(strict and distinct == 1),
                      strict_multiple_distinct_ev=int(strict and distinct >= 2),
                      stepped_or_range_additional_shape=int(range_only))
        if strict:
            strict_distinct[distinct] += 1
    return {**counts, 'group_reasons': dict(reasons), 'scan_energy_shapes': dict(scan_shapes),
            'strict_distinct_ev_histogram': dict(strict_distinct)}


def by_adduct(groups):
    adducts = defaultdict(lambda: defaultdict(list))
    for key, entries in groups.items():
        for item in entries:
            value = item[1]['adduct']
            adducts[value if value else '(missing)'][key].append(item)
    return {adduct: summarize(subgroups) for adduct, subgroups in sorted(adducts.items())}


def run(inputs, out):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    columns = ['normalized_smiles', 'inchikey14', *(column for _, column in METADATA_FIELDS)]
    table = pq.read_table(verified_train(inputs), columns=columns, filters=[('ingest_lib', '=', SOURCE)])
    if table.num_rows != SOURCES_SCANS:
        raise ValueError('Released natural-product source row count changed')
    identify = identity_function()
    metric, raw = defaultdict(list), defaultdict(list)
    inputs_summary, scans = Counter(), Counter()
    for index, row in enumerate(table.to_pylist()):
        scan = {key: row[column] for key, column in METADATA_FIELDS}
        scans['timsTOF'] += scan['instrument'] == DOMAIN[0]
        if scan['instrument'] != DOMAIN[0]:
            continue
        scans['multi_value_ev_array'] += isinstance(scan['ce_ev'], (list, tuple)) and len(scan['ce_ev']) >= 2
        key, original = identify(row['normalized_smiles']), row['inchikey14']
        if key is not None:
            metric[key].append((index, scan))
        else:
            inputs_summary['missing_metric_identity_rows'] += 1
        if original:
            raw[original].append((index, scan))
        else:
            inputs_summary['missing_raw_inchikey14_rows'] += 1
    report = dict(status='metadata_census', source=SOURCE, train_sha256=TRAIN_SHA,
                  source_scans=table.num_rows, timstof_scans=scans['timsTOF'],
                  multi_value_ev_array_scans=scans['multi_value_ev_array'], metadata_columns=columns,
                  input_exclusions=dict(inputs_summary), metric_structures=summarize(metric),
                  raw_inchikey14_groups=summarize(raw), metric_per_adduct=by_adduct(metric),
                  raw_inchikey14_per_adduct=by_adduct(raw), no_test_read=True, peak_arrays_decoded=False,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False,
                  scope=('Acquisition-domain counts on official released training rows only. Grouping by '
                         'one adduct and admitting stepped or range eV are diagnostics. The census does '
                         'not replay effective spectra, APEX, library score, candidate width or ranking.'))
    raw_report = (json.dumps(report, sort_keys=True, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw_report)
    print(json.dumps(dict(aggregate_sha256=sha256(raw_report).hexdigest(), **report)), flush=True)


def build(out):
    delta = HERE.parent / 'reference_delta/mfam_timstof_holdout_eligibility.py'
    train_pin = run_path(str(delta))['TRAIN_SHA']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(SOURCE=SOURCE, SOURCES_SCANS=SOURCES_SCANS, RESULT=RESULT, DOMAIN=DOMAIN, ENERGIES=ENERGIES,
                     METADATA_FIELDS=METADATA_FIELDS, RANGE_SHAPES=RANGE_SHAPES, TRAIN_SHA=train_pin)
    setup = ('from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
             'from hashlib import file_digest,sha256\nimport json,re,subprocess,sys\n'
             'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")')
    code = '\n\n'.join((setup, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                        functions(delta, ('verified_train',)),
                        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'v80_split_acquisition_physics.py', ('native_key',)),
                        functions(HERE / 'class1_v80_c41_precedence_probe.py', (energy_shape.__name__,)),
                        functions(HERE / 'production_v80_c41_precedence.py', ('in_c41_domain',)),
                        functions(Path(__file__), ('summarize', 'by_adduct', 'run')),
                        'run(inputs,Path("/kaggle/working"))')) + '\n'
    compile(code, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMPETITION],
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=[], docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(observer_output=RESULT, timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), allow_nan=False))
