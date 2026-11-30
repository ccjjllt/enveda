"""Build the Kaggle CPU bridge from an identity-audited RIKEN roster to v80 input."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import zlib

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-pc-guard-acquisition-bridge'
ANONYMOUS = 'riken_pc_guard_queries.parquet'
FIRST_SEAL = 'pc_guard_identity_audit.json'
FIELDS = ('instrument_type', 'collision_energy_orig', 'collision_energy_orig_units', 'base_peak_intensity')


def bridge(out, audit_ref, audit_sha, expected, query_ref, query_sha):
    import csv
    from collections import Counter
    import pyarrow as pa
    import pyarrow.parquet as pq

    audit_path = checked(mounted(FIRST_SEAL, audit_ref.split('/')[1]), audit_sha)
    audit = json.loads(audit_path.read_bytes())
    if (audit['status'] != 'AUDITED' or audit['cases'] != 80 or audit['audited_80_official_id_overlaps']
            or audit['audited_generic_scaffold_overlaps'] or audit['strata'] != {'weak': 64, 'strong': 16}
            or audit['source_sha256'] != query_sha):
        raise ValueError('The mounted roster has no matching official-identity exclusion proof')
    pins = audit['output_sha256']
    original = pq.read_table(checked(audit_path.with_name(ANONYMOUS), pins[ANONYMOUS]))
    roster_path = checked(audit_path.with_name('riken_pc_guard_roster.json'), pins['riken_pc_guard_roster.json'])
    sample = checked(audit_path.with_name('sample_submission.csv'), pins['sample_submission.csv'])
    ids = set(json.loads(roster_path.read_bytes())['roster'])
    with sample.open(newline='') as handle:
        if [r['molecule_id'] for r in csv.DictReader(handle)] != sorted(ids):
            raise ValueError('Molecule order differs between the identity proof and the placeholder')

    grouped, _, _, _ = roster(expected)
    base = list(query_rows(grouped))
    raw = [record[2][6] for mid in sorted(grouped) for record in grouped[mid]]
    frozen = pq.read_table(checked(mounted(QUERY_FILE, query_ref.split('/')[1]), query_sha))
    if base != frozen.to_pylist() or len(base) != len(raw):
        raise ValueError('Original RIKEN scan order or physical input differs from the frozen source')
    selected = [(row, acquisition) for row, acquisition in zip(base, raw, strict=True)
                if row['molecule_id'] in ids and row['adduct'] == '[M+H]+']
    if [row for row, _ in selected] != original.to_pylist() or len(selected) != audit['scans']:
        raise ValueError('The selected raw records do not reproduce the audited anonymous scans')

    counts = Counter()
    rows = []
    for row, acquisition in selected:
        mid = row['molecule_id']
        counts[mid] += 1
        rows.append(dict(row, spectrum_id=f'{mid}_{counts[mid]}', **dict(zip(FIELDS, acquisition, strict=True))))
    if set(counts) != ids or max(counts.values()) > 3 or any(not row['instrument_type'] for row in rows):
        raise ValueError('Invalid anonymous scan roster or absent measured instrument')
    schema = pa.schema([*original.schema, ('spectrum_id', pa.string()),
                        *((name, pa.string()) for name in FIELDS[:-1]), (FIELDS[-1], pa.float64())])
    test = out / 'test.parquet'
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), test)
    (out / sample.name).write_bytes(sample.read_bytes())
    write_json(out / 'acquisition_bridge_seal.json', dict(
        status='BRIDGED', identity_audit=audit_ref, identity_audit_sha256=audit_sha,
        audited_queries_sha256=pins[ANONYMOUS], source_query_sha256=query_sha, cases=len(ids), scans=len(rows),
        input_fields=schema.names, instruments=dict(Counter(row['instrument_type'] for row in rows)),
        source_units=dict(Counter(str(row['collision_energy_orig_units']) for row in rows)),
        output_sha256={path.name: digest(path) for path in (test, out / sample.name)}))


def build(out, audit_ref, audit_sha):
    if not re.fullmatch(r'jiyujia/enveda-075-riken-pc-guard-identity-audit/[1-9]\d*', audit_ref):
        raise ValueError('An exact identity-audit kernel version is required')
    if not re.fullmatch(r'[a-f0-9]{64}', audit_sha):
        raise ValueError('The audited result digest is required')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fp = run_path(str(SUPPORT / 'riken_fp_uniq.py'))
    receipt = json.loads((REFS / '075-riken-fp-uniq-2026-11-28.json').read_bytes())
    history = json.loads((REFS / '075-riken-library-replication-2026-11-28.json').read_bytes())['result']
    expected = dict(family=history['query_instrument'], availability=history['availability'])
    query_sha = receipt['query_seal']['query_sha256']
    with TemporaryDirectory(prefix='riken-acquisition-source-') as tmp:
        stage = Path(tmp) / 'freezer'
        if fp['build'](stage, 'freeze') != receipt['freeze_runtime_sha256']:
            raise ValueError('The restored original scan selection has a different source digest')
        tree = ast.parse((stage / 'run.py').read_text())
        embedded, = (node for node in ast.walk(tree) if isinstance(node, ast.Dict)
                     and any(getattr(key, 'value', None) == 'riken_cohort.py' for key in node.keys))
        blob, source_sha = ast.literal_eval(embedded)['riken_cohort.py']
    raw = zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest() != source_sha:
        raise ValueError('The original RIKEN reconstruction helper differs')
    source = raw.decode()
    columns = "'collision_energy_orig_units','collision_energy_ev']"
    capture = "(row['ms2_mzs'], row['ms2_normalized_intensities'], row['collision_energy_ev']))"
    if source.count(columns) != 1 or source.count(capture) != 1:
        raise ValueError('The original raw scan attachment point changed')
    source = source.replace(columns, columns[:-1] + ",'base_peak_intensity']")
    source = source.replace(capture, capture[:-1] + f', tuple(row[key] for key in {FIELDS!r}))')
    compile(source, 'riken_cohort.py', 'exec')
    packed = common['pack'](source.encode())
    constants = ('RIKEN_REF', 'RIKEN_FILE', 'RIKEN_PIN', 'TRAIN_PIN', 'COMPETITION', 'QUERY_FILE',
                 'COHORT_SIZE', 'SCAN_COUNT', 'COLUMNS')
    runtime = '\n\n'.join((
        '''import base64,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')''', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={fp[name]!r}' for name in constants),
        f'FIELDS={FIELDS!r}\nANONYMOUS={ANONYMOUS!r}\nFIRST_SEAL={FIRST_SEAL!r}',
        functions(SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json', 'roster', 'query_rows')),
        functions(Path(__file__), ('bridge',)),
        f'''with tempfile.TemporaryDirectory(prefix='riken-acquisition-bridge-') as directory:
    blob,pin={packed!r}
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=pin: raise ValueError('Changed original reconstruction code')
    Path(directory,'riken_cohort.py').write_bytes(raw)
    sys.path.insert(0,directory)
    bridge(out,{audit_ref!r},{audit_sha!r},{expected!r},{receipt['freeze']!r},{query_sha!r})''',
    ))
    compile(runtime, SLUG, 'exec')
    sources = [fp['RIKEN_REF'], receipt['freeze'], audit_ref]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[fp['COMPETITION']], dataset_sources=[common['WHEEL']], kernel_sources=sources)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), sources=sources, identity_audit_sha256=audit_sha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--audit-ref', required=True)
    parser.add_argument('--audit-sha', required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
