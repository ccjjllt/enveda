"""Count blind precursor windows reached by the Li library's incremental references."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
sys.path.insert(0, str(HERE.parent / 'source_rank_fusion'))

import los_np60_fpnet_cache as np60


SLUG = 'enveda-075-li2023-plant-mzvault-blind-windows'
AUDITED_REF = 'jiyujia/enveda-075-li2023-plant-mzvault-coverage/1'
AUDITED = 'li2023_mzvault_coverage.json'
ROWS = 'li2023_mzvault_overlap_rows.json'
RESULT = 'li2023_mzvault_blind_windows.json'
MODES = ('new_identity', 'no_same_identity_polarity_precursor')
WINDOWS = ('10ppm', '0.02Da')


def author_references(inputs, pin):
    path = mounted(inputs, AUDITED_REF, AUDITED, pin)
    report = json.loads(path.read_bytes())
    if (report['status'] != 'audited' or report['competition_submission'] is not False
            or report['benchmark_labels_read'] is not False or report['observed_precursor_window_da'] != .02):
        raise ValueError('Require the exact label-free APEX metadata audit')
    frozen = path.with_name(ROWS).read_bytes()
    if sha256(frozen).hexdigest() != report['rows_sha256']:
        raise ValueError('The authors and APEX identity records changed')
    raw = json.loads(frozen)
    identities = {json.dumps(row['metric_identity']): row for row in raw['identities']}
    candidates = []
    for row in raw['measured_spectra_with_metric_identity']:
        identity = json.dumps(row['metric_identity'])
        if row['mass_compatibility'] != 'unique_mass_compatible_adduct' or any(
                x['scope'] == 'stock_metadata' and x['polarity_relation'] == 'same_polarity'
                for x in row['apex_same_identity_precursor']):
            continue
        ions = row['mass_compatible_adducts']
        if len(ions) != 1:
            raise ValueError('The adduct inference must be uniquely mass compatible')
        new = not any(x['scope'] == 'stock_metadata' for x in identities[identity]['apex_identity_occurrences'])
        candidates.append((row['spectrum_id'], identity, ions[0]['adduct'], row['reported_precursor_mz'], new))
    sizes = (len(candidates), len({row[1] for row in candidates}),
             sum(row[-1] for row in candidates), len({row[1] for row in candidates if row[-1]}))
    if sizes != (91, 36, 25, 13) or len({r[0] for r in candidates}) != 91:
        raise ValueError('Expected the exact 91 incremental reference records and subset')
    return candidates


def mounted(inputs, ref, name, pin):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    with path.open('rb') as stream:
        observed = file_digest(stream, 'sha256').hexdigest()
    if observed != pin:
        raise ValueError(f'Frozen input bytes changed for {name}')
    return path


def match_windows(rows, cases, scans, references):
    by_query, by_adduct = defaultdict(list), defaultdict(list)
    for row in rows:
        by_query[row['molecule_id']].append((row['adduct'], row['precursor_mz']))
        by_adduct[row['adduct']].append(row['molecule_id'])
    if len(by_query) != cases or len(rows) != scans or any(
            type(mz) not in (int, float) or not isfinite(mz) or mz <= 0
            for group in by_query.values() for _, mz in group):
        raise ValueError('Malformed or incomplete fixed anonymous query metadata')
    matches = {mode: {window: defaultdict(set) for window in WINDOWS} for mode in MODES}
    found_ids = {mode: {window: set() for window in WINDOWS} for mode in MODES}
    for mid, group in by_query.items():
        for adduct, mz in group:
            for _, identity, ion, precursor, new in references:
                if ion != adduct:
                    continue
                delta = abs(precursor - mz)
                widths = (1e-5 * mz, .02)
                for window, width in zip(WINDOWS, widths, strict=True):
                    if delta <= width:
                        modes = MODES if new else MODES[1:]
                        for mode in modes:
                            matches[mode][window][mid].add(identity)
                            found_ids[mode][window].add(identity)
    result = {mode: {window: dict(queries=len(matches[mode][window]),
                                 query_identity_pairs=sum(map(len, matches[mode][window].values())),
                                 distinct_reference_identities=len(found_ids[mode][window]))
                     for window in WINDOWS} for mode in MODES}
    return dict(cases=cases, scans=scans, queries_by_adduct={k: len(set(v)) for k, v in by_adduct.items()},
                windows=result)


def run(inputs, out, pins):
    import pyarrow.parquet as pq

    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('casmi2022_holdout_labels.csv')):
        raise ValueError('Blind window census cannot mount validation labels')
    references = author_references(inputs, pins['audit_seal'])
    fields = ('molecule_id', 'adduct', 'precursor_mz')
    reports = {}
    for cohort, spec in pins['remote_queries'].items():
        path = mounted(inputs, spec['ref'], 'test.parquet', spec['query_pin'])
        rs = pq.read_table(path, columns=list(fields)).to_pylist()
        reports[cohort] = match_windows(rs, spec['cases'], spec['scans'], references)
    raw = zlib.decompress(base64.b85decode(pins['np60_encoded']))
    if sha256(raw).hexdigest() != pins['np60_pin']:
        raise ValueError('The exact NP60 held-out acquisition changed')
    reports['np60'] = match_windows(pq.read_table(BytesIO(raw), columns=list(fields)).to_pylist(), 60, 98, references)
    receipt = dict(status='audited', author_coverage_ref=AUDITED_REF, author_coverage_sha256=pins['audit_seal'],
                   remote_queries=pins['remote_queries'], np60_sha256=pins['np60_pin'], results=reports,
                   labels_read=False, peaks_read=False, competition_submission=False,
                   scope='An inferred author adduct must equal the recorded query adduct. Counts are only mass windows, '
                         'before exact peak matching, origin filtering within each panel, or variant eligibility.')
    (out / RESULT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='audited', results=reports)), flush=True)


def build(out, np60_donor):
    coverage = json.loads((REFS / '075-li2023-plant-mzvault-coverage-2026-11-29.json').read_bytes())
    casmi = json.loads((REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())['verified_assets']['blind']
    main = json.loads((REFS / '075-native-head-c34-logits-2026-11-29.json').read_bytes())['package']['inputs']['blind']
    if coverage['status'] != 'VERIFIED' or coverage['ref'] != AUDITED_REF:
        raise ValueError('The reference inventory has not been independently verified')
    blob, _ = np60.notebook_inputs(np60_donor)
    remote = dict(casmi2022=dict(ref=casmi['ref'], query_pin=casmi['manifest']['outputs']['test.parquet']['sha256'],
                                 cases=177, scans=177),
                  main512=dict(ref=main['ref'], query_pin=main['query_sha256'], cases=512, scans=988))
    pins = dict(audit_seal=coverage['result_sha256'], remote_queries=remote, np60_encoded=blob, np60_pin=np60.QUERY_PIN)
    constants = '\n'.join(f'{k} = {globals()[k]!r}' for k in ('AUDITED_REF', 'AUDITED', 'ROWS', 'RESULT', 'MODES', 'WINDOWS'))
    source = '\n\n'.join(('import base64,json,zlib\nfrom collections import defaultdict\n'
                             'from hashlib import file_digest,sha256\nfrom io import BytesIO\n'
                             'from math import isfinite\nfrom pathlib import Path', constants,
                             *(getsource(f) for f in (mounted, author_references, match_windows, run)),
                             f'run(Path("/kaggle/input"),Path("/kaggle/working"),{pins!r})\n'))
    compile(source, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[],
                kernel_sources=[AUDITED_REF, *(r['ref'] for r in remote.values())], competition_sources=[],
                docker_image=run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), audited_sha256=pins['audit_seal'], output=RESULT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--np60-donor', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
