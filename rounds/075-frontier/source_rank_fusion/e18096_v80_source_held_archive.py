"""Build an anonymous E18096 acquisition bridge and a source-held native v80 replay."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18096_v80_c34_formula_supply as current
import timstof_np_v2_e18096 as panel
from pc_guard_riken_stage import INPUT_COLUMNS, prepare_book
from pluskal_v80_acquisition_archive import write_package
from production import BASE_SHA, META_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
BRIDGE = 'enveda-075-e18096-v80-acquisition-bridge'
ARCHIVE = 'enveda-075-e18096-v80-source-held'
BRIDGE_SEAL = 'acquisition_bridge_seal.json'
RAW_SCANS = 'e180_scan_pipeline_queries_ce.parquet'
SOURCE_MASK = ('enveda180',)
ENERGIES = {'20.0': 55, '40.0': 96, '60.0': 90}
POLICY = ('Replay all 96 qualified independent identities on the original v80 path with their reported timsTOF eV. '
          'Exclude Enveda-180 reference spectra and near copies, keeping the original official structure pool. '
          'Archive the native C34, C41, physical model evidence and original terminal lists. '
          'No labels in the GPU replay and no competition submission.')
EXTRA_ARTIFACTS = ('pc_lists.json', 'four_source_lists.json', 'baseline_submission.csv', 'candidate_audit.json',
                   *(f'{kind}_work/{kind}_{name}' for kind in ('ice', 'gl')
                     for name in ('in.json', 'out.json', 'out.json.meta.json')))


def acquisition_key(row):
    return json.dumps([row[k] for k in SCAN_COLUMNS if k != 'spectrum_id'], separators=(',', ':'), allow_nan=False)


def project_queries(inputs, out, pins):
    import csv
    from collections import Counter, defaultdict, deque
    from math import isfinite

    import pyarrow as pa
    import pyarrow.parquet as pq

    qualification = checked(mounted(inputs, pins['qualification_ref'], INPUT_SEAL), pins['qualification_seal'])
    proof = json.loads(qualification.read_bytes())
    audit = proof['audit']
    if ((proof['status'], proof['stage'], proof['cases'], proof['scans'], proof['no_labels'],
         proof['competition_submission'], proof['output_sha256'], proof['pins']['train']) != (
            'sealed', 'qualification', CASES, SCANS, True, False, pins['qualification_rows'], pins['train'])
            or audit['excluded'] or audit['scan_eV'] != ENERGIES
            or (audit['prior_scaffold_disjoint'], audit['both_scaffold_disjoint']) != (74, 7)
            or audit['source_hashes'][RAW_SCANS] != pins['original_scans']):
        raise ValueError('The independently audited E18096 acquisition cohort changed')
    released = json.loads(checked(qualification.with_name(INPUT_ROWS), pins['qualification_rows']).read_bytes())
    groups = released['groups']
    ids = [f'E96_{ordinal:04d}' for ordinal in range(1, CASES + 1)]
    if set(groups) != set(ids) or groups.keys() != released['cases'].keys():
        raise ValueError('Expected the original 96 opaque query aliases')

    raw = checked(mounted(inputs, pins['original_scan_ref'], RAW_SCANS), pins['original_scans'])
    fields = tuple(sorted(INPUT_FIELDS - {'molecule_id', 'spectrum_id'}))
    raw_rows = pq.read_table(raw, columns=[*fields, 'collision_energy_status'])
    if len(raw_rows) != SCANS:
        raise ValueError('The pinned source spectrum count differs')

    candidates = defaultdict(deque)
    energy_counts = Counter()
    for row in raw_rows.to_pylist():
        ce = row['collision_energy_ev']
        text = re.sub(r'\s*eV\s*$', '', str(row['collision_energy_orig']), flags=re.I).strip('[]() ')
        values = re.split(r'[,;\s]+', text)
        declared = {float(v) for v in values} if all(re.fullmatch(r'\d+(?:\.\d+)?', v) for v in values) else set()
        if (row['instrument_type'] != 'timsTOF' or row['ionization_mode'] != 'positive' or row['adduct'] != '[M+H]+'
                or row['collision_energy_orig_units'] != 'eV' or row['collision_energy_status'] != 'exact_single_ev'
                or len(ce) != 1 or ce[0] not in (20, 40, 60) or set(ce) != declared
                or row['base_peak_intensity'] != 1.0 or not isfinite(row['precursor_mz'])
                or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities']) or len(row['ms2_mzs']) < 4):
            raise ValueError('A source scan failed authentic reported single-eV provenance')
        energy_counts[str(float(ce[0]))] += 1
        candidates[acquisition_key(row)].append({name: row[name] for name in fields})
    if dict(energy_counts) != ENERGIES or any(
            len({row['collision_energy_orig'] for row in matches}) != 1 for matches in candidates.values()):
        raise ValueError('Spectrum projection is ambiguous or the source energy counts changed')

    rows = []
    for alias in ids:
        for ordinal, scan in enumerate(groups[alias], 1):
            sid = f'{alias}_{ordinal:02d}'
            matches = candidates[acquisition_key(scan)]
            if set(scan) != set(SCAN_COLUMNS) or scan['spectrum_id'] != sid or not matches:
                raise ValueError('A pinned anonymous acquisition does not reproduce a reported source spectrum')
            rows.append(dict(matches.popleft(), molecule_id=alias, spectrum_id=sid))
    if len(rows) != SCANS or any(candidates.values()) or {r['molecule_id'] for r in rows} != set(ids):
        raise ValueError('The bridge did not preserve all 96 identities and 241 measured scans')

    schema = pa.schema([('molecule_id', pa.string()), ('spectrum_id', pa.string()),
                        *(raw_rows.schema.field(field) for field in fields)])
    test = out / 'test.parquet'
    sample = out / 'sample_submission.csv'
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), test, compression='zstd')
    with sample.open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((alias, 'CCO') for alias in ids)
    report = dict(status='BRIDGED', policy=POLICY, cases=CASES, scans=SCANS,
                  identity_audit=pins['qualification_ref'], identity_audit_sha256=pins['qualification_seal'],
                  audited_queries_sha256=pins['qualification_rows'], source_query_sha256=pins['original_scans'],
                  train_sha256=pins['train'], source_holdout=list(SOURCE_MASK), scan_eV=ENERGIES,
                  input_fields=schema.names, labels_exported=False, competition_submission=False,
                  output_sha256={p.name: digest(p) for p in (test, sample)})
    (out / BRIDGE_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


def qualification_pins():
    q = json.loads((REFERENCES / '075-timstof-np-v2-e18096-2026-11-30.json').read_bytes())
    coverage = json.loads((REFERENCES / '075-e18096-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    seal = q['qualification_seal']
    pinned = coverage['stages']['blind']['result']['inputs']
    assertable = (q['status'], q['qualification_kernel_status'], coverage['status'], seal['status'], seal['cases'],
                  seal['scans'], seal['no_labels'], seal['competition_submission'])
    if (assertable != ('VERIFIED', 'COMPLETE', 'VERIFIED', 'sealed', current.CASES, current.SCANS, True, False)
            or q['qualification_ref'] != current.QUALIFIED or q['archived_panel'] != panel.PANEL
            or (pinned['qualification_ref'], pinned['qualification_seal'], pinned['qualification_data']) != (
                q['qualification_ref'], q['qualification_seal_sha256'], seal['output_sha256'])
            or seal['audit']['excluded'] or seal['audit']['scan_eV'] != ENERGIES or seal['pins'] != panel.PINS):
        raise ValueError('Exact v80 C34 and independent E18096 qualification receipts disagree')
    return dict(qualification_ref=q['qualification_ref'], qualification_seal=q['qualification_seal_sha256'],
                qualification_rows=seal['output_sha256'], original_scan_ref=q['archived_panel'],
                original_scans=seal['audit']['source_hashes'][RAW_SCANS], train=seal['pins']['train'])


def build_bridge(owner, out):
    if owner != current.OWNER:
        raise ValueError('The raw acquisition projection requires the original J account')
    pins = qualification_pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('BRIDGE_SEAL', 'RAW_SCANS', 'SOURCE_MASK', 'ENERGIES', 'POLICY')}
    constants.update(CASES=current.CASES, SCANS=current.SCANS, INPUT_SEAL=current.INPUT_SEAL,
                     INPUT_ROWS=current.INPUT_ROWS, SCAN_COLUMNS=panel.SCAN_COLUMNS, INPUT_FIELDS=INPUT_COLUMNS)
    runtime = '\n\n'.join(('from hashlib import file_digest\nimport json,re\nfrom pathlib import Path',
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                           getsource(acquisition_key), getsource(project_queries),
                           f'project_queries(Path("/kaggle/input"),Path("/kaggle/working"),{pins!r})')) + '\n'
    compile(runtime, BRIDGE, 'exec')
    meta = dict(id=f'{owner}/{BRIDGE}', title=BRIDGE, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[pins['qualification_ref'], pins['original_scan_ref']], dataset_sources=[],
                docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_exported=False,
                         qualification_pins=pins, cases=current.CASES, scans=current.SCANS,
                         outputs=[BRIDGE_SEAL, 'test.parquet', 'sample_submission.csv']))


def build_archive(owner, original, bridge_ref, bridge_seal, bridge_pin, out, bridge_kind='notebook'):
    if not re.fullmatch(rf'(?:jiyujia|qingyu1232|zhuating|ccjjllt)/{BRIDGE}/[1-9][0-9]*', bridge_ref):
        raise ValueError('Use the exact private completed acquisition bridge or its byte-identical mirror')
    raw = bridge_seal.read_bytes()
    seal = json.loads(raw)
    pins = qualification_pins()
    files = seal['output_sha256']
    if (sha256(raw).hexdigest() != bridge_pin or seal['status'] != 'BRIDGED' or seal['policy'] != POLICY
            or (seal['cases'], seal['scans']) != (current.CASES, current.SCANS)
            or seal['identity_audit'] != pins['qualification_ref'] or seal['identity_audit_sha256'] != pins['qualification_seal']
            or seal['audited_queries_sha256'] != pins['qualification_rows'] or seal['source_query_sha256'] != pins['original_scans']
            or seal['train_sha256'] != pins['train'] or tuple(seal['source_holdout']) != SOURCE_MASK
            or seal['scan_eV'] != ENERGIES or seal['labels_exported'] or seal['competition_submission']
            or set(seal['input_fields']) != INPUT_COLUMNS or set(files) != {'test.parquet', 'sample_submission.csv'}
            or any(not re.fullmatch('[0-9a-f]{64}', value) for value in files.values())):
        raise ValueError('The verified acquisition bridge and exact independent E18096 qualification differ')
    source = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original / 'kernel-metadata.json').read_bytes()
    if (sha256(source).hexdigest(), sha256(metadata).hexdigest()) != (BASE_SHA, META_SHA):
        raise ValueError('The frozen 0.511 v80 notebook or original T4 metadata differs')
    book = prepare_book(json.loads(source), bridge_pin, seal, bridge_slug=BRIDGE, blocked_sources=SOURCE_MASK)
    tail = book['cells'][-1]
    code = ''.join(tail['source'])
    marker = "artifacts = ['acquisition_bridge_seal.json',"
    if code.count(marker) != 1:
        raise ValueError('The native stage archival point changed')
    code = code.replace(marker, marker + '\n                 ' + ', '.join(map(repr, EXTRA_ARTIFACTS)) + ',')
    compile(code, ARCHIVE, 'exec')
    tail.update(id='e18096-v80-source-held-archive', source=code.splitlines(keepends=True))
    content = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    meta = json.loads(metadata)
    if len(content) >= 1_000_000 or meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']:
        raise ValueError('Expected an offline native T4 notebook with admissible source size')
    meta.pop('id_no')
    meta.update(id=f'{owner}/{ARCHIVE}', title=ARCHIVE, code_file='experiment.ipynb', is_private=True)
    bridge_sources = {'notebook': 'kernel_sources', 'dataset': 'dataset_sources'}
    meta[bridge_sources[bridge_kind]].append(bridge_ref)
    return write_package(out, meta, content, dict(device='NvidiaTeslaT4', labels_mounted=False,
                         bridge_sha256=bridge_pin, bridge_ref=bridge_ref, bridge_kind=bridge_kind,
                         query_sha256=files['test.parquet'], qualification_pins=pins,
                         cases=current.CASES, scans=current.SCANS, policy=POLICY, source_sha256=BASE_SHA,
                         source_metadata_sha256=META_SHA,
                         outputs=['pc_guard_blind_seal.json', 'pc_guard_gpu_archive.json', 'koushik_stock.csv',
                                  'e004_candidate_inputs.json', *EXTRA_ARTIFACTS]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage, build in (('bridge', build_bridge), ('archive', build_archive)):
        args = stages.add_parser(stage)
        args.set_defaults(build=build)
        args.add_argument('--owner', default=current.OWNER, choices=('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt'))
        args.add_argument('--out', required=True, type=Path)
        if stage == 'archive':
            args.add_argument('--original', required=True, type=Path)
            args.add_argument('--bridge-ref', required=True)
            args.add_argument('--bridge-seal', required=True, type=Path)
            args.add_argument('--bridge-pin', required=True)
            args.add_argument('--bridge-kind', choices=('notebook', 'dataset'), default='notebook')
    parsed = vars(parser.parse_args())
    builder = parsed.pop('build')
    parsed.pop('stage')
    print(json.dumps(builder(**parsed)))
