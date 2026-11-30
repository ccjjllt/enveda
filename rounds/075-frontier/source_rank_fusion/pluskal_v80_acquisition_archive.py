"""Package the measured Pluskal64 acquisition bridge and original v80 replay."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

from pc_guard_riken_stage import INPUT_COLUMNS, prepare_book
from production import BASE_SHA, META_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
BRIDGE = 'enveda-075-pluskal-v80-acquisition-bridge'
ARCHIVE = 'enveda-075-pluskal-v80-source-held'
BRIDGE_SEAL = 'acquisition_bridge_seal.json'
BLIND_SEAL = 'native_head_training_blind_seal.json'
LABEL_SEAL = 'native_head_partition_seal.json'
LABELS = 'native_head_validation_labels.json'
SOURCE = 'pluskal_ms2'
INSTRUMENT = 'Orbitrap'
CASES = 64
SOURCE_MASK = ('pluskal',)
FT_POLICY = ('Withhold native Pluskal spectra and acquisition aliases in spectral references. '
             'Remove native near copies from independent sources. Keep public structure supply unchanged.')
INPUT_FIELDS = tuple(sorted(INPUT_COLUMNS))


def partition_labels(inputs, label_ref, label_sha, roster_sha):
    path = checked(mounted(inputs, label_ref, LABEL_SEAL), label_sha)
    labels = json.loads(path.read_bytes())
    expected = (labels['status'], labels['scope'], labels['cases'], labels['source_roster_sha256'],
                labels['competition_submission'], labels['new_model_requests'])
    if expected != ('sealed', 'validation', 256, roster_sha, False, 0):
        raise ValueError('The frozen independent validation partition has changed')
    rows = json.loads(checked(path.with_name(LABELS), labels['outputs'][LABELS]['sha256']).read_bytes())
    ids = [row['molecule_id'] for row in rows]
    partition_pin = sha256(('\n'.join(ids) + '\n').encode()).hexdigest()
    if (len(rows) != 256 or ids != sorted(set(ids)) or partition_pin != labels['query_ids_sha256']
            or len({row['scaffold_component'] for row in rows}) != 256):
        raise ValueError('Opaque labels or scaffold components disagree with the sealed partition')
    selected = [row for row in rows if row['source'] == SOURCE and row['instrument'] == INSTRUMENT
                and row['split'] == 'external']
    identities = {json.dumps(row['official_identity'], sort_keys=True, separators=(',', ':'), allow_nan=False)
                  for row in selected}
    if len(selected) != CASES or len(identities) != CASES:
        raise ValueError('Expected the original 64 scaffold-disjoint Pluskal Orbitrap identities')
    return selected


def project_queries(inputs, out, blind_ref, blind_sha, label_ref, label_sha, *, select_ids):
    import csv
    from collections import Counter
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, blind_ref, BLIND_SEAL), blind_sha)
    seal = json.loads(path.read_bytes())
    quota = seal['quotas'][f'external/{SOURCE}/{INSTRUMENT}']
    if ((seal['status'], seal['mode'], seal['cases'], seal['scans'], seal['labels_exported'],
         seal['competition_submission'], seal['new_model_requests'], quota['kept'])
            != ('sealed', 'blind', 512, 988, False, False, 0, CASES)):
        raise ValueError('The original anonymous acquisition roster differs')
    if seal['isolation']['riken80']['cases'] != 80 or seal['excluded_inventory_components'] <= 0:
        raise ValueError('Missing independent development and RIKEN isolation evidence')
    ids = select_ids(seal['roster_sha256'])

    for filename in ('test.parquet', 'sample_submission.csv'):
        checked(path.with_name(filename), seal['outputs'][filename]['sha256'])
    with path.with_name('sample_submission.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError('Unexpected original sample schema')
        sample = list(reader)
    sample_ids = [row['molecule_id'] for row in sample]
    if (len(sample) != 512 or sample_ids != sorted(set(sample_ids)) or any(row['smiles'] != 'CCO' for row in sample)
            or sha256(('\n'.join(sample_ids) + '\n').encode()).hexdigest() != seal['roster_sha256']):
        raise ValueError('The original anonymous placeholder IDs differ')

    original = pq.read_table(path.with_name('test.parquet'))
    old_ids, old_sids = (original[name].to_pylist() for name in ('molecule_id', 'spectrum_id'))
    original_scans = ''.join(f'{mid}/{sid}\n' for mid, sid in zip(old_ids, old_sids, strict=True))
    if (len(old_ids) != 988 or sorted(set(old_ids)) != sample_ids or len(set(old_sids)) != 988
            or sha256(original_scans.encode()).hexdigest() != seal['scans_sha256']
            or not set(INPUT_FIELDS) <= set(original.column_names)):
        raise ValueError('The sealed scan IDs, acquisition schema or ordering differ')
    index_type = original.schema.field('molecule_id').type
    keep = pc.is_in(original['molecule_id'], value_set=pa.array(ids, type=index_type))
    rows = original.filter(keep).select([name for name in original.column_names if name in INPUT_FIELDS])
    mids, sids = (rows[name].to_pylist() for name in ('molecule_id', 'spectrum_id'))
    counts = Counter(mids)
    if (sorted(counts) != ids or set(counts.values()) - {1, 2}
            or set(rows['instrument_type'].to_pylist()) != {INSTRUMENT}
            or set(rows['ionization_mode'].to_pylist()) != {'positive'}
            or set(rows['adduct'].to_pylist()) != {'[M+H]+'}):
        raise ValueError('Changed Pluskal measured scan cohort')
    with (out / 'sample_submission.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((mid, 'CCO') for mid in ids)
    pq.write_table(rows, out / 'test.parquet', compression='zstd')
    files = ('test.parquet', 'sample_submission.csv')
    report = dict(status='BRIDGED', policy=FT_POLICY, source=SOURCE, instrument=INSTRUMENT, cases=CASES,
                  scans=len(rows), blind_ref=blind_ref, blind_seal_sha256=blind_sha,
                  label_partition=label_ref, identity_audit_sha256=label_sha,
                  audited_queries_sha256=seal['outputs']['test.parquet']['sha256'],
                  roster_sha256=seal['roster_sha256'],
                  source_holdout=list(SOURCE_MASK),
                  opaque_scan_ids_sha256=sha256(''.join(f'{mid}/{sid}\n' for mid, sid in zip(mids, sids, strict=True)).encode()).hexdigest(),
                  input_fields=rows.column_names, labels_exported=False, competition_submission=False,
                  output_sha256={name: digest(out / name) for name in files})
    (out / BRIDGE_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(cases=CASES, scans=len(rows), policy=FT_POLICY)), flush=True)


def pinned_rosters():
    roster = json.loads((REFS / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    split = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    blind = roster['verified']['blind']
    labels = split['partitions']['validation']
    if (roster['status'] != 'VERIFIED' or split['status'] != 'VERIFIED'
            or labels['seal']['source_roster_sha256'] != blind['seal']['roster_sha256']
            or blind['seal']['quotas'][f'external/{SOURCE}/{INSTRUMENT}']['kept'] != CASES):
        raise ValueError('The published isolation and immutable roster receipts do not agree')
    return blind, labels


def build_bridge(owner, out, version=1):
    if version < 1:
        raise ValueError('The target Kaggle version must be positive')
    blind, labels = pinned_rosters()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    imports = 'import json\nfrom hashlib import file_digest, sha256\nfrom pathlib import Path'
    constants = {key: globals()[key] for key in ('BRIDGE_SEAL', 'BLIND_SEAL', 'LABEL_SEAL', 'LABELS', 'SOURCE',
                                                'INSTRUMENT', 'CASES', 'SOURCE_MASK', 'FT_POLICY', 'INPUT_FIELDS')}
    call = (f'inputs=Path("/kaggle/input")\n'
            f'def select_ids(roster_sha):\n'
            f'    rows = partition_labels(inputs, {labels["ref"]!r}, {labels["seal_sha256"]!r}, roster_sha)\n'
            f'    return [row["molecule_id"] for row in rows]\n\n'
            f'project_queries(inputs, Path("/kaggle/working"), {blind["ref"]!r}, {blind["seal_sha256"]!r}, '
            f'{labels["ref"]!r}, {labels["seal_sha256"]!r}, select_ids=select_ids)')
    runtime = '\n\n'.join((imports, '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                           functions(Path(__file__), ('partition_labels', 'project_queries')), call)) + '\n'
    compile(runtime, BRIDGE, 'exec')
    mounts = [blind['ref'], labels['ref']]
    meta = dict(id=f'{owner}/{BRIDGE}', title=BRIDGE, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', label_projection_only=True,
                         outputs=[BRIDGE_SEAL, 'test.parquet', 'sample_submission.csv']), version=version)


def verified_bridge(bridge_seal, bridge_pin):
    raw = bridge_seal.read_bytes()
    seal = json.loads(raw)
    blind, labels = pinned_rosters()
    if (sha256(raw).hexdigest() != bridge_pin or seal['status'] != 'BRIDGED' or seal['cases'] != CASES
            or seal['instrument'] != INSTRUMENT or seal['source'] != SOURCE or not CASES <= seal['scans'] <= 2 * CASES
            or seal['blind_ref'] != blind['ref'] or seal['blind_seal_sha256'] != blind['seal_sha256']
            or seal['identity_audit_sha256'] != labels['seal_sha256'] or seal['label_partition'] != labels['ref']
            or seal['roster_sha256'] != blind['seal']['roster_sha256'] or seal['policy'] != FT_POLICY
            or seal['audited_queries_sha256'] != blind['seal']['outputs']['test.parquet']['sha256']
            or seal['labels_exported'] or seal['competition_submission'] or tuple(seal['source_holdout']) != SOURCE_MASK
            or set(seal['input_fields']) != INPUT_COLUMNS
            or set(seal['output_sha256']) != {'test.parquet', 'sample_submission.csv'}
            or any(not re.fullmatch('[0-9a-f]{64}', v) for v in seal['output_sha256'].values())):
        raise ValueError('The verified bridge and original independent acquisition bytes do not agree')
    return seal


def build_mirror(owner, bridge_seal, bridge_pin, anonymous_sample, out):
    seal = verified_bridge(bridge_seal, bridge_pin)
    raw = anonymous_sample.read_bytes()
    name = 'sample_submission.csv'
    if sha256(raw).hexdigest() != seal['output_sha256'][name]:
        raise ValueError('The original anonymous placeholder roster changed')
    reader = csv.DictReader(StringIO(raw.decode()))
    sample = list(reader)
    ids = [row['molecule_id'] for row in sample]
    if (reader.fieldnames != ['molecule_id', 'smiles'] or len(sample) != CASES or ids != sorted(set(ids))
            or any(not re.fullmatch(r'm_[0-9a-f]{24}', mid) for mid in ids)
            or any(row['smiles'] != 'CCO' for row in sample)):
        raise ValueError('The mirror can carry only the frozen opaque IDs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('BRIDGE_SEAL', 'BLIND_SEAL', 'SOURCE', 'INSTRUMENT', 'CASES',
                                                'SOURCE_MASK', 'FT_POLICY', 'INPUT_FIELDS')}
    pins = dict(seal['output_sha256'], **{BRIDGE_SEAL: bridge_pin})
    call = (f'out=Path("/kaggle/working")\n'
            f'project_queries(Path("/kaggle/input"),out,{seal["blind_ref"]!r},{seal["blind_seal_sha256"]!r},'
            f'{seal["label_partition"]!r},{seal["identity_audit_sha256"]!r},select_ids=lambda _: {ids!r})\n'
            f'for name, expected in {pins!r}.items():\n'
            f'    checked(out / name, expected)\n'
            f'print("Verified byte-identical anonymous Pluskal bridge", flush=True)')
    runtime = '\n\n'.join(('import json\nfrom hashlib import file_digest, sha256\nfrom pathlib import Path',
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                           functions(Path(__file__), ('project_queries',)), call)) + '\n'
    compile(runtime, BRIDGE, 'exec')
    meta = dict(id=f'{owner}/{BRIDGE}', title=BRIDGE, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[seal['blind_ref']], dataset_sources=[], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_mounted=False,
                         bridge_sha256=bridge_pin, outputs=pins, cases=CASES, scans=seal['scans']))


def build_archive(owner, original, bridge_ref, bridge_seal, bridge_pin, out):
    if not re.fullmatch(rf'(?:jiyujia|qingyu1232|zhuating|ccjjllt)/{BRIDGE}/[1-9][0-9]*', bridge_ref):
        raise ValueError('Mount the exact completed Pluskal bridge version')
    seal = verified_bridge(bridge_seal, bridge_pin)
    source = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original / 'kernel-metadata.json').read_bytes()
    if sha256(source).hexdigest() != BASE_SHA or sha256(metadata).hexdigest() != META_SHA:
        raise ValueError('The original published v80 source or T4 metadata differs')
    book = prepare_book(json.loads(source), bridge_pin, seal, bridge_slug=BRIDGE, blocked_sources=SOURCE_MASK)
    tail = book['cells'][-1]
    code = ''.join(tail['source'])
    anchor = "artifacts = ['acquisition_bridge_seal.json', 'submission_pre_apex_extlib.csv', 'pc_guard_post_apex.csv',"
    if code.count(anchor) != 1:
        raise ValueError('The original stage sealing point changed')
    code = code.replace(anchor, anchor + "\n                 'baseline_submission.csv', 'candidate_audit.json',")
    compile(code, ARCHIVE, 'exec')
    tail.update(id='pluskal-v80-source-held-archive', source=code.splitlines(keepends=True))
    content = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    meta = json.loads(metadata)
    if len(content) >= 1_000_000 or meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']:
        raise ValueError('Unexpected full offline original GPU notebook size or shape')
    meta.pop('id_no')
    meta.update(id=f'{owner}/{ARCHIVE}', title=ARCHIVE, code_file='experiment.ipynb', is_private=True)
    meta['kernel_sources'].append(bridge_ref)
    return write_package(out, meta, content, dict(device='NvidiaTeslaT4', labels_mounted=False,
                         bridge_sha256=bridge_pin, cases=CASES, scans=seal['scans'], policy=FT_POLICY,
                         source_sha256=BASE_SHA, source_metadata_sha256=META_SHA,
                         outputs=['pc_guard_blind_seal.json', 'pc_guard_gpu_archive.json', 'koushik_stock.csv']))


def write_package(out, meta, code, receipt, *, version=1):
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / meta['code_file']).write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/{version}', runtime_sha256=sha256(code).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), private=True, internet=False,
                competition_submission=False, mounts=meta['kernel_sources'], **receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage, build in (('bridge', build_bridge), ('mirror', build_mirror), ('archive', build_archive)):
        args = stages.add_parser(stage)
        args.set_defaults(build=build)
        args.add_argument('--out', required=True, type=Path)
        args.add_argument('--owner', required=True, choices=('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt'))
        if stage == 'bridge':
            args.add_argument('--version', type=int, default=1)
        else:
            args.add_argument('--bridge-seal', required=True, type=Path)
            args.add_argument('--bridge-pin', required=True)
            if stage == 'mirror':
                args.add_argument('--anonymous-sample', required=True, type=Path)
            else:
                args.add_argument('--original', required=True, type=Path)
                args.add_argument('--bridge-ref', required=True)
    parsed = vars(parser.parse_args())
    builder = parsed.pop('build')
    parsed.pop('stage')
    print(json.dumps(builder(**parsed)))
