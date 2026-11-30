"""Replay the same CASMI v4 using independently recovered acquisition metadata."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as missing
from production_npx import replace_once
from production_v80_c34_depth import serialize
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-native-ce'
AUDIT_REF = 'jiyujia/enveda-075-casmi2022-native-ce-audit/1'
AUDIT = 'casmi2022_native_ce_manifest.json'
AUDIT_ROWS = 'casmi2022_native_ce_by_spectrum.csv'
JOIN = 'casmi2022_native_ce_join.json'
COMPARISON = 'casmi2022_v4_native_ce_comparison.json'
PAIRED = 'casmi2022_v4_native_ce_paired.csv'


def file_for(inputs, reference, filename):
    result, = {path.resolve() for path in inputs.rglob(filename) if reference.split('/')[1] in path.parts}
    return result


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Frozen input digest differs for {path.name}')
    return raw


def apply_native_metadata(inputs, panel, work, audit_pin):
    import csv
    from io import StringIO
    from math import isfinite

    import pyarrow as pa
    import pyarrow.parquet as pq

    provenance = file_for(inputs, AUDIT_REF, AUDIT)
    audit = json.loads(checked(provenance, audit_pin))
    if (audit['status'] not in ('complete', 'partial') or audit['roster_rows'] != CASES
            or audit['cohort_roster_sha256'] != ROSTER_PIN or audit['labels_exported'] is not False
            or audit['competition_submission'] is not False or audit['new_model_requests'] != 0):
        raise ValueError('Expected the completed source scan audit for this anonymous cohort')
    table_path = panel / 'test.parquet'
    original_pin = sha256(table_path.read_bytes()).hexdigest()
    if original_pin != QUERY_PIN:
        raise ValueError('Measured metadata may only be applied to the immutable missing-CE input')
    audit_rows = audit['outputs'][AUDIT_ROWS]
    raw = checked(provenance.with_name(AUDIT_ROWS), audit_rows['sha256'])
    if len(raw) != audit_rows['bytes']:
        raise ValueError('Measured acquisition CSV length differs')
    records = list(csv.DictReader(StringIO(raw.decode())))
    original = pq.read_table(table_path)
    rows = original.to_pylist()
    if (len(records) != CASES or len(rows) != CASES or
            [(r['molecule_id'], r['spectrum_id']) for r in records] !=
            [(r['molecule_id'], r['spectrum_id']) for r in rows]):
        raise ValueError('Source acquisition rows do not match both anonymous identifiers in order')

    def energy(value):
        scalar = float(value) if value else None
        if scalar is not None and (not isfinite(scalar) or scalar <= 0):
            raise ValueError('Source collision energy is outside the audited numeric domain')
        return scalar

    changes = {}
    for row, measured in zip(rows, records, strict=True):
        ev = energy(measured['mzml_collision_energy_electronvolt'])
        nce = energy(measured['mzml_normalized_collision_energy_percent'])
        if (ev is not None or nce is not None) != (measured['audit_status'] == 'verified'):
            raise ValueError('Numeric energy disagrees with the exact scan and unit audit')
        instrument = (measured['instrument_model'], measured['instrument_model_accession'])
        if instrument not in (('', ''), ('Q Exactive HF', 'MS:1002523')):
            raise ValueError('The instrument category lacks the original Q Exactive HF CV')
        orbitrap = instrument[1] == 'MS:1002523'
        if orbitrap:
            row['instrument_type'] = 'Orbitrap'
        if ev is not None:
            row.update(collision_energy_ev=ev, collision_energy_orig=ev, collision_energy_orig_units='eV')
        elif nce is not None:
            row.update(collision_energy_orig=nce, collision_energy_orig_units='NCE')
        changes[row['molecule_id']] = dict(ev=ev, nce=nce, instrument=orbitrap, audit_status=measured['audit_status'])

    recorded_ev = sum(row['ev'] is not None for row in changes.values())
    recorded_nce = sum(row['nce'] is not None for row in changes.values())
    nce_only = sum(row['ev'] is None and row['nce'] is not None for row in changes.values())
    orbitrap = sum(row['instrument'] for row in changes.values())
    quality = audit['quality']
    if (recorded_ev, recorded_nce, orbitrap) != (quality['declared_electronvolt'],
                                               quality['declared_normalized_percent'],
                                               quality['instrument_model_verified']):
        raise ValueError('Measured acquisition coverage differs from the source scan census')
    if not recorded_ev and not recorded_nce and not orbitrap:
        raise ValueError('No verified acquisition metadata was available to replay')
    allowed = {'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units', 'instrument_type'}
    keep = [name for name in original.column_names if name not in allowed]
    patched = pa.Table.from_pylist(rows, schema=original.schema)
    dest = table_path.with_suffix('.part')
    pq.write_table(patched, dest, compression='zstd')
    reopened = pq.read_table(dest)
    if not reopened.equals(patched) or not reopened.select(keep).equals(original.select(keep)):
        raise ValueError('Measured metadata replay changed a peak, mass, query identifier or adduct')
    dest.replace(table_path)
    result = dict(status='sealed', source_ref=AUDIT_REF, source_sha256=audit_pin, source_rows_sha256=audit_rows['sha256'],
                  original_query_sha256=original_pin, query_sha256=sha256(table_path.read_bytes()).hexdigest(),
                  roster_sha256=ROSTER_PIN, cases=CASES, labels_read=False, competition_submission=False,
                  recorded_ev=recorded_ev, recorded_nce=recorded_nce, nce_only=nce_only,
                  instrument_verified=orbitrap, changes=changes)
    (work / JOIN).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: result[name] for name in ('recorded_ev', 'recorded_nce', 'nce_only', 'instrument_verified')}),
          flush=True)
    return result


def paired_score(inputs, out, pins):
    import csv
    from io import StringIO
    from math import fsum

    global QUERY_PIN, MEASURED_JOIN
    pred = file_for(inputs, pins['prediction_ref'], BLIND_SEAL)
    seal = json.loads(checked(pred, pins['prediction']))
    joined = json.loads(checked(pred.with_name(JOIN), seal['hashes'][JOIN]))
    if (joined['status'] != 'sealed' or joined['source_ref'] != AUDIT_REF or joined['source_sha256'] != pins['audit']
            or joined['original_query_sha256'] != QUERY_PIN or joined['query_sha256'] != seal['query_sha256']
            or joined['roster_sha256'] != ROSTER_PIN or joined['cases'] != CASES or len(joined['changes']) != CASES
            or joined['labels_read'] is not False or joined['competition_submission'] is not False):
        raise ValueError('Only the source-pinned acquisition overlay may replace the original query digest')
    QUERY_PIN, MEASURED_JOIN = joined['query_sha256'], joined
    grade_holdout(inputs, out, pins['prediction_ref'], pins['prediction'], pins['exposure_ref'], pins['exposure'])
    old = file_for(inputs, pins['control_ref'], SCORE_FILE)
    control = json.loads(checked(old, pins['control']))
    new = json.loads((out / SCORE_FILE).read_bytes())
    if (control['status'] != 'scored' or control['cases'] != new['cases'] or new['cases'] != 42
            or control['prediction_seal_sha256'] != pins['control_prediction']
            or control['ce'] != 'missing' or new['ce'] != 'measured-overlay'
            or control['eligible_ids_sha256'] != new['eligible_ids_sha256']):
        raise ValueError('The measured and missing acquisition runs must use the same fixed holdout')
    before = list(csv.DictReader(StringIO(checked(old.with_name(RANKS_FILE), control['ranks_sha256']).decode())))
    after = list(csv.DictReader((out / RANKS_FILE).read_text().splitlines()))
    if [r['molecule_id'] for r in before] != [r['molecule_id'] for r in after]:
        raise ValueError('Measured and missing acquisition results must use the same held row order')
    arms = [arm for arm in new['metrics'] if arm in control['metrics']]
    rows = []
    for prior, actual in zip(before, after, strict=True):
        mid = prior['molecule_id']
        change = joined['changes'][mid]
        row = dict(molecule_id=mid, measured_ev=change['ev'], measured_nce=change['nce'], instrument=change['instrument'])
        for arm in arms:
            row[f'missing_{arm}'], row[f'measured_{arm}'] = int(prior[arm]), int(actual[arm])
        rows.append(row)

    def summarize(cohort):
        summary = {}
        for arm in arms:
            pairs = [(r[f'missing_{arm}'], r[f'measured_{arm}']) for r in cohort]
            if pairs:
                summary[arm] = dict(
                    delta_mrr25=fsum((1 / b if b else 0) - (1 / a if a else 0) for a, b in pairs) / len(pairs),
                    changed_ranks=sum(a != b for a, b in pairs),
                    gained_top1=sum(a != 1 and b == 1 for a, b in pairs),
                    lost_top1=sum(a == 1 and b != 1 for a, b in pairs),
                    gained_top25=sum(not a and bool(b) for a, b in pairs),
                    lost_top25=sum(bool(a) and not b for a, b in pairs),
                )
        return dict(cases=len(cohort), metrics=summary)

    target = out / PAIRED
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', pins=pins, cases=len(rows), competition_submission=False,
                  profiles=dict(all=summarize(rows), measured_ev=summarize([r for r in rows if r['measured_ev'] is not None]),
                                nce_only=summarize([r for r in rows if r['measured_ev'] is None and r['measured_nce'] is not None]),
                                unchanged_input=summarize([r for r in rows if r['measured_ev'] is None and
                                                           r['measured_nce'] is None and not r['instrument']])),
                  measured=new, missing_control_sha256=pins['control'], paired_sha256=sha256(target.read_bytes()).hexdigest())
    (out / COMPARISON).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build_predict(base, out, audit_pin):
    prior = json.loads((REFS / '075-casmi2022-v4-missing-ce-2026-11-29.json').read_bytes())
    if prior['status'] != 'VERIFIED':
        raise ValueError('The original missing acquisition run has not been independently verified')
    book = json.loads(checked(base / 'experiment.ipynb', prior['predict_notebook_sha256']))
    metadata = json.loads((base / 'kernel-metadata.json').read_bytes())

    i = 1
    setup = ''.join(book['cells'][i]['source'])
    anchor = 'read_blind_inputs(INPUT, _four_root, ROOT)'
    helper = '\n'.join((f'{AUDIT_REF=}', f'{AUDIT=}', f'{AUDIT_ROWS=}', f'{JOIN=}', getsource(file_for),
                        getsource(checked), getsource(apply_native_metadata), anchor,
                        f'_measured_join = apply_native_metadata(INPUT, _four_root, ROOT, {audit_pin!r})',
                        "QUERY_PIN = _measured_join['query_sha256']"))
    book['cells'][i]['source'] = replace_once(setup, anchor, helper).splitlines(keepends=True)
    last = ''.join(book['cells'][-1]['source'])
    for old, new in (
        ("'four_reference_audit.json', 'four_inner_reference.json', 'v43_execution_receipt.json',",
         "JOIN, 'four_reference_audit.json', 'four_inner_reference.json', 'v43_execution_receipt.json',"),
        ('measured_ce=0, unknown_instrument=CASES,',
         "measured_ce=_measured_join['recorded_ev'] + _measured_join['nce_only'], "
         "unknown_instrument=CASES - _measured_join['instrument_verified'], native_metadata_sha256=check_file(JOIN),"),
        ('Unmodified model handling of authentic missing collision energy and instrument. No CE imputation.',
         'Exact source mzML collision energy and instrument where verified. Unverified values remain missing.'),
    ):
        last = replace_once(last, old, new)
    book['cells'][-1]['source'] = last.splitlines(keepends=True)
    for i, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{i}', 'exec')
    metadata.update(id=f'jiyujia/{SLUG}', title=SLUG)
    metadata['kernel_sources'].append(AUDIT_REF)
    packed = serialize(book)
    if len(packed) >= 1_000_000:
        raise ValueError('The exact replay exceeds Kaggle notebook size')
    raw_metadata = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(packed)
    (out / 'kernel-metadata.json').write_bytes(raw_metadata)
    return dict(ref=f'jiyujia/{SLUG}/1', audit_pin=audit_pin, notebook_sha256=sha256(packed).hexdigest(),
                metadata_sha256=sha256(raw_metadata).hexdigest(), bytes=len(packed), mounts=metadata['kernel_sources'])


def build_score(out, prediction_pin, audit_pin):
    prior = json.loads((REFS / '075-casmi2022-v4-missing-ce-2026-11-29.json').read_bytes())
    if prior['status'] != 'VERIFIED':
        raise ValueError('The original missing acquisition score has not been verified')
    pins = dict(prediction_ref=f'jiyujia/{SLUG}/1', prediction=prediction_pin, audit=audit_pin,
                control_ref=prior['grade_ref'], control=prior['result_sha256'], control_prediction=prior['prediction_seal_sha256'],
                exposure_ref=prior['exposure_ref'], exposure=prior['exposure_sha256'])
    grader = getsource(missing.grade_holdout)
    grader = replace_once(grader, "or seal['measured_ce'] or seal['unknown_instrument'] != CASES",
                          "or seal['native_metadata_sha256'] != seal['hashes'][JOIN] "
                          "or seal['measured_ce'] != MEASURED_JOIN['recorded_ev'] + MEASURED_JOIN['nce_only'] "
                          "or seal['unknown_instrument'] != CASES - MEASURED_JOIN['instrument_verified']")
    grader = replace_once(grader, "ce='missing'", "ce='measured-overlay'")
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('BLIND_SEAL', 'BLIND_PIN', 'BLIND_REF', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'PREDICTIONS', 'LABEL_REF',
             'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')
    constants = {name: getattr(missing, name) for name in names}
    constants.update(AUDIT_REF=AUDIT_REF, JOIN=JOIN, COMPARISON=COMPARISON, PAIRED=PAIRED, MEASURED_JOIN=None)
    runtime = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'import json, subprocess, sys\nfrom pathlib import Path\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(file_for), getsource(checked), grader, getsource(paired_score),
        f'paired_score(inputs, Path("/kaggle/working"), {pins!r})',
    ))
    slug = SLUG + '-score'
    compile(runtime, slug, 'exec')
    refs = [pins['prediction_ref'], pins['control_ref'], pins['exposure_ref'], missing.LABEL_REF]
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    raw_metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw_metadata)
    return dict(ref=f'jiyujia/{slug}/1', mounts=refs, outputs=[COMPARISON, PAIRED],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw_metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--audit-pin', required=True)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--prediction-pin')
    args = cli.parse_args()
    if not re.fullmatch('[a-f0-9]{64}', args.audit_pin):
        cli.error('Use the exact source audit SHA-256')
    if args.role == 'predict' and args.base:
        built = build_predict(args.base, args.out, args.audit_pin)
    elif args.role == 'score' and re.fullmatch('[a-f0-9]{64}', args.prediction_pin or ''):
        built = build_score(args.out, args.prediction_pin, args.audit_pin)
    else:
        cli.error('Prediction needs the archived base notebook and scoring needs the completed prediction seal')
    print(json.dumps(built))
