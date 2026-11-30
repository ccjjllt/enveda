"""Rebuild the original anonymous MassBank C34 inputs on their owning account."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_c34_full_reservoir as full
import mb110_maxsim_deep_recall as deep
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SOURCE = 'jiyujia/enveda-075b-external-massbank-202611/1'
SOURCE_FILE = 'pipeline_queries.parquet'
SOURCE_PIN = '74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'
BRIDGE_SLUG = 'enveda-075-mb110-native-ce-query'
BRIDGE_REF = f'{OWNER}/{BRIDGE_SLUG}/1'
BRIDGE_SEAL = 'mb110_native_ce_query_seal.json'
QUERIES = 'test.parquet'
QUERY_PIN = '626d355e2c682172f9e49d5e0d6bc1153f56a10a3fef593c8de7919a20dfb7b0'
CASES, SCANS = 110, 170
FULL_REF = f'{OWNER}/{full.SLUG}/1'
NORMALIZED_REF = f'{OWNER}/{deep.PREP_SLUG}/1'
RAW_TABLE_PIN = '36393061dbf8d5ad861686426abc89ed1eaec9e500d8b4a1916b5a170e8fea59'
NORMALIZED_TABLE_PIN = '7da153a7775c9698d3e2096449f69b8bf28692cc9f812cdd50be0257bfc366be'
WITNESS_OWNER = 'qingyu1232'
WITNESS_SLUG = 'enveda-075-mb110-c34-canonical-witness'
WITNESS_REF = f'{WITNESS_OWNER}/{WITNESS_SLUG}/1'
WITNESS_FILE = 'mb110_c34_canonical_witness.json'
CANONICAL_FORMAT = 'c34-v1: query utf8, rank u32, literal utf8, key utf8 or bytes, score f64 big endian'
PUBLIC_NOTEBOOK_PIN = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
PUBLIC_ENV_PIN = '2fb4d2f329805d7cae230abe318c9a1901c4198692a7ef67134f82fccf7c5ec0'


def file_digest(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def bridge(inputs, out):
    import pandas as pd

    path = file_for(inputs, SOURCE, SOURCE_FILE)
    if file_digest(path) != SOURCE_PIN:
        raise ValueError('The owner-side MassBank acquisition parquet is not the exact original input')
    rows = pd.read_parquet(path)
    if (len(rows) != SCANS or rows['molecule_id'].nunique() != CASES or not rows['spectrum_id'].is_unique
            or any(term in column for column in rows for term in ('smiles', 'inchikey', 'truth'))
            or not all(isinstance(value, str) and value.startswith('MSBNK-') for value in rows['spectrum_id'])):
        raise ValueError('Expected the original MassBank110 acquisition roster without identities or truths')
    rows['spectrum_id'] = ['S' + sha256(('mb110/' + value).encode()).hexdigest()[:18] for value in rows['spectrum_id']]
    if not rows['spectrum_id'].is_unique:
        raise ValueError('Anonymized acquisition IDs are not unique')
    query = out / QUERIES
    rows.to_parquet(query, index=False)
    if file_digest(query) != QUERY_PIN:
        query.unlink()
        raise ValueError('Anonymized acquisition parquet differs from the prior independently sealed bytes')
    report = dict(status='sealed', source=dict(ref=SOURCE, file=SOURCE_FILE, sha256=SOURCE_PIN),
                  cases=CASES, scans=SCANS, labels_read=False, labels_exported=False, competition_submission=False,
                  output=dict(file=QUERIES, sha256=QUERY_PIN, bytes=query.stat().st_size))
    seal = out / BRIDGE_SEAL
    seal.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({**report, 'seal_sha256': file_digest(seal)}), flush=True)


def build_bridge(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('SOURCE', 'SOURCE_FILE', 'SOURCE_PIN', 'BRIDGE_SEAL', 'QUERIES', 'QUERY_PIN', 'CASES', 'SCANS')
    runtime = '\n\n'.join((
        'import json\nfrom hashlib import sha256\nfrom pathlib import Path',
        '\n'.join(f'{key}={globals()[key]!r}' for key in constants),
        *(getsource(helper) for helper in (blind.file_for, file_digest, bridge)),
        "bridge(Path('/kaggle/input'), Path('/kaggle/working'))\n",
    ))
    return deep.package(out, OWNER, BRIDGE_SLUG, (SOURCE,), common, runtime, (BRIDGE_SEAL, QUERIES))


def canonical_table(table, expected, normalized):
    from struct import pack

    key_column, key_type = ('identity', pa.binary(16)) if normalized else ('author_key', pa.string())
    schema = pa.schema([('molecule_id', pa.string()), ('rank', pa.int32()), ('smiles', pa.string()),
                        (key_column, key_type), ('c34_score', pa.float64())])
    if not table.schema_arrow.equals(schema, check_metadata=False):
        raise ValueError('Unexpected ordered C34 artifact schema')
    rows, scored = sha256(), sha256()
    last, count = None, 0
    for mid, data in cases_from_row_groups(table, expected, schema.names):
        ranks, keys = data['rank'], data[key_column]
        if ((last is not None and mid <= last) or ranks != list(range(1, len(ranks) + 1))
                or len(set(keys)) != len(ranks)):
            raise ValueError('C34 query, rank or author identity ordering changed')
        frame_query = mid.encode('utf-8')
        frame_query = pack('>I', len(frame_query)) + frame_query
        count += len(ranks)
        for rank, literal, key, score in zip(ranks, data['smiles'], keys, data['c34_score'], strict=True):
            if not literal or not key or not isfinite(score):
                raise ValueError('Unexpected empty or nonfinite C34 value')
            literal = literal.encode('utf-8')
            key = key if normalized else key.encode('utf-8')
            frame = frame_query + pack('>II', rank, len(literal)) + literal + pack('>I', len(key)) + key
            rows.update(frame)
            scored.update(frame + pack('>d', score))
        last = mid
    if count != 355534 or len(expected) != 101:
        raise ValueError('Canonical witness does not describe the complete archived candidate table')
    return dict(rows=count, queries=len(expected), rows_sha256=rows.hexdigest(),
                rows_and_scores_sha256=scored.hexdigest())


def witness(inputs, out, raw_ref, raw_pin, normalized_ref, normalized_pin):
    require_blind(inputs)
    raw_path = file_for(inputs, raw_ref, SEAL)
    normalized_path = file_for(inputs, normalized_ref, PREP_SEAL)
    raw = json.loads(checked(raw_path, raw_pin))
    normalized = json.loads(checked(normalized_path, normalized_pin))
    expected = raw['accepted']
    if (raw['status'] != 'sealed' or normalized['status'] != 'sealed' or len(expected) != 101
            or any(seal['competition_submission'] is not False or seal['no_labels'] is not True
                   or (seal['cases'], seal['scans']) != (CASES, SCANS) for seal in (raw, normalized))
            or raw['candidate_count'] != 355534 or sum(expected.values()) != 355534
            or raw['exact_gpu_heads'] != len(expected) or raw['inputs']['query_sha256'] != QUERY_PIN
            or normalized['source'] != dict(ref=raw_ref, sha256=raw_pin, inputs=raw['inputs'])
            or raw['abstained'] != normalized['abstained']
            or normalized['totals'] != dict(original=355534, normalized=355534, invalid=0, aliases=0)
            or normalized['counts'] != {mid: dict(original=n, normalized=n, invalid=0, aliases=0)
                                        for mid, n in expected.items()}
            or (raw['output']['sha256'], normalized['output']['sha256']) != (RAW_TABLE_PIN, NORMALIZED_TABLE_PIN)):
        raise ValueError('The original two archive versions do not match the separately verified seals')
    raw_table = checked_parquet(raw_path.with_name(RESERVOIR), raw['output'], RESERVOIR)
    normalized_table = checked_parquet(normalized_path.with_name(PREP_FILE), normalized['output'], PREP_FILE)
    report = dict(status='verified', encoding=CANONICAL_FORMAT, no_labels=True, no_rows_exported=True,
                  competition_submission=False,
                  raw=dict(ref=raw_ref, seal_sha256=raw_pin, parquet_sha256=raw['output']['sha256'],
                           **canonical_table(raw_table, expected, False)),
                  normalized=dict(ref=normalized_ref, seal_sha256=normalized_pin,
                                  parquet_sha256=normalized['output']['sha256'],
                                  **canonical_table(normalized_table, expected, True)))
    raw_report = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / WITNESS_FILE).write_bytes(raw_report)
    print(json.dumps({**report, 'seal_sha256': sha256(raw_report).hexdigest()}), flush=True)


def build_witness(out):
    verified = json.loads((full.REFS / '075-mb110-c34-full-reservoir-2026-11-30.json').read_bytes())
    raw_ref, raw_pin = verified['ref'], verified['result_sha256']
    normalized_ref, normalized_pin = deep.DEEP_RELAY_POOL
    if (verified['status'] != 'VERIFIED' or raw_ref != f'{WITNESS_OWNER}/{full.SLUG}/1'
            or verified['result']['output']['sha256'] != RAW_TABLE_PIN
            or normalized_ref != f'{WITNESS_OWNER}/{deep.PREP_SLUG}/1'):
        raise ValueError('Expected the independent verified original reservoir versions')
    constants = dict(RESERVOIR=full.RESERVOIR, SEAL=full.SEAL, PREP_FILE=deep.PREP_FILE,
                     PREP_SEAL=deep.PREP_SEAL, LIMIT=full.LIMIT)
    constants.update({name: globals()[name] for name in (
        'CASES', 'SCANS', 'QUERY_PIN', 'RAW_TABLE_PIN', 'NORMALIZED_TABLE_PIN', 'CANONICAL_FORMAT', 'WITNESS_FILE')})
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helpers = (blind.checked, blind.file_for, deep.checked_parquet, deep.cases_from_row_groups,
               deep.require_blind, canonical_table, witness)
    runtime = '\n\n'.join((
        'import json\nimport pyarrow as pa\nimport pyarrow.parquet as pq\n'
        'from hashlib import file_digest,sha256\nfrom math import isfinite\nfrom pathlib import Path',
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        *(getsource(fn) for fn in helpers),
        f'witness(Path("/kaggle/input"),Path("/kaggle/working"),{raw_ref!r},{raw_pin!r},'
        f'{normalized_ref!r},{normalized_pin!r})\n',
    ))
    return deep.package(out, WITNESS_OWNER, WITNESS_SLUG, (raw_ref, normalized_ref),
                        common, runtime, (WITNESS_FILE,))


def load_witness(path, pin):
    if path is None and pin is None:
        return None
    if path is None or not re.fullmatch('[a-f0-9]{64}', pin or ''):
        raise ValueError('Pass the exact verified reference witness and its raw SHA-256')
    a = json.loads(blind.checked(path, pin))
    q_raw = json.loads((full.REFS / '075-mb110-c34-full-reservoir-2026-11-30.json').read_bytes())
    expected = {
        'raw': (q_raw['ref'], q_raw['result_sha256'], RAW_TABLE_PIN),
        'normalized': (*deep.DEEP_RELAY_POOL, NORMALIZED_TABLE_PIN),
    }
    if (set(a) != {'status', 'encoding', 'no_labels', 'no_rows_exported', 'competition_submission',
                   *expected}
            or (a['status'], a['encoding'], a['no_labels'], a['no_rows_exported'], a['competition_submission'])
            != ('verified', CANONICAL_FORMAT, True, True, False)):
        raise ValueError('Unexpected private canonical witness format')
    for group, pins in expected.items():
        block = a[group]
        if ((block['ref'], block['seal_sha256'], block['parquet_sha256']) != pins
                or (block['rows'], block['queries']) != (355534, 101)
                or any(not re.fullmatch('[a-f0-9]{64}', block[key])
                       for key in ('rows_sha256', 'rows_and_scores_sha256'))):
            raise ValueError('Canonical witness does not bind the expected original immutable versions')
    return dict(ref=WITNESS_REF, sha256=pin, raw=a['raw'], normalized=a['normalized'])


def verify_equivalence(path, seal, expected, reference, normalized):
    output, key = seal['output'], 'normalized' if normalized else 'raw'
    base = reference[key]
    table = checked_parquet(path.with_name(output['file']), output, output['file'])
    measured = canonical_table(table, expected, normalized)
    if any(measured[name] != base[name] for name in measured):
        print(json.dumps(dict(status='canonical_mismatch', group=key,
                              ordered_rows_equal=measured['rows_sha256'] == base['rows_sha256'],
                              float64_scores_equal=measured['rows_and_scores_sha256'] == base['rows_and_scores_sha256'],
                              expected=base, observed=measured)), flush=True)
        raise ValueError('Owner-side ordered C34 rows or exact score values differ from the independent witness')
    seal['canonical_equivalence'] = dict(witness_ref=reference['ref'], witness_sha256=reference['sha256'],
                                         reference=base, encoding=CANONICAL_FORMAT,
                                         parquet_bytes_equal=output['sha256'] == base['parquet_sha256'],
                                         **measured)
    path.write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')


def run_full(inputs, out, bridge_ref, bridge_pin, pins, code, env, reference):
    path = file_for(inputs, bridge_ref, BRIDGE_SEAL)
    if digest(path) != bridge_pin:
        raise ValueError('Unexpected MassBank bridge seal')
    seal = json.loads(path.read_bytes())
    query = path.with_name(QUERIES)
    if (seal['status'] != 'sealed' or seal['labels_read'] is not False or seal['labels_exported'] is not False
            or seal['competition_submission'] is not False or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['source'] != dict(ref=SOURCE, file=SOURCE_FILE, sha256=SOURCE_PIN)
            or seal['output'] != dict(file=QUERIES, sha256=QUERY_PIN, bytes=query.stat().st_size)
            or digest(query) != QUERY_PIN):
        raise ValueError('Wrong exact anonymous query from the owner-side bridge')
    run(inputs, out, pins, query, code, env)
    receipt_path = out / SEAL
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt['candidate_count'], receipt['exact_gpu_heads']) != (355534, 101):
        raise ValueError('Full C34 output differs from the independently verified reservoir')
    if reference:
        verify_equivalence(receipt_path, receipt, receipt['accepted'], reference, False)
    elif receipt['output']['sha256'] != RAW_TABLE_PIN:
        raise ValueError('Full C34 output differs from the independently verified reservoir')
    print(json.dumps(dict(status='reproduced', parquet_sha256=receipt['output']['sha256'],
                          canonical_equivalence=receipt.get('canonical_equivalence'),
                          seal_sha256=digest(receipt_path))), flush=True)


def verify_normalized(inputs, out, source_ref, source_pin, reference):
    path = out / PREP_SEAL
    raw = path.read_bytes()
    seal = json.loads(raw)
    if seal['totals'] != dict(original=355534, normalized=355534, invalid=0, aliases=0):
        raise ValueError('Normalized candidate rows differ from the independently verified reservoir')
    if reference:
        source = file_for(inputs, source_ref, SOURCE_SEAL)
        previous = json.loads(checked(source, source_pin))['canonical_equivalence']
        if (previous['witness_ref'], previous['witness_sha256'], previous['reference']) != (
                reference['ref'], reference['sha256'], reference['raw']):
            raise ValueError('Original owner-side rows were not verified against the same independent witness')
        expected = {mid: n['normalized'] for mid, n in seal['counts'].items()}
        verify_equivalence(path, seal, expected, reference, True)
        raw = path.read_bytes()
    elif seal['output']['sha256'] != NORMALIZED_TABLE_PIN:
        raise ValueError('Normalized candidate rows differ from the independently verified reservoir')
    print(json.dumps(dict(status='reproduced', parquet_sha256=seal['output']['sha256'],
                          canonical_equivalence=seal.get('canonical_equivalence'),
                          seal_sha256=sha256(raw).hexdigest())), flush=True)


def build_full(out, author_notebook, bridge_pin, bridge_ref=BRIDGE_REF, reference=None):
    if not deep.pinned(bridge_ref, BRIDGE_SLUG, bridge_pin) or not bridge_ref.startswith(OWNER + '/'):
        raise ValueError('Pass the exact completed owner-side bridge version and seal hash')
    native, parity, depth = full.native, full.parity, full.depth
    notebook = native.checked(author_notebook, PUBLIC_NOTEBOOK_PIN).read_bytes()
    outer = json.loads(notebook)['cells']
    wrapped = native.literals(''.join(outer[4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = base64.b64decode(wrapped['FROZEN_B64'], validate=True)
    if sha256(inner).hexdigest() != wrapped['FROZEN_SHA256']:
        raise ValueError('The original public notebook payload changed')
    cells = json.loads(inner)['cells']
    selector, settings = (''.join(cells[index]['source']) for index in (34, 26))
    if sha256(selector.encode()).hexdigest() != native.CELL_PIN or sha256(settings.encode()).hexdigest() != PUBLIC_ENV_PIN:
        raise ValueError('The public authored selector or its original settings differ')
    code = native.literals(selector, 'CORE', 'V17_PATCH', 'RUNNER')
    env = parity.original_environment(settings)
    if env['CASMI_POP_UNION'] != '200' or code['CORE'].count('PC_N1 = 5000\n') != 1:
        raise ValueError('The authentic author coarse budgets no longer match')
    replace = full.replace_once
    export = replace(depth.patch_selection(code['V17_PATCH']), 'len(deep_tail) >= 75:', f'len(deep_tail) >= {full.LIMIT - 25}:')
    runner = replace(depth.patch_runner(code['RUNNER']), 'limit=100, original_limit=25,', f'limit={full.LIMIT}, original_limit=25,')
    runner = replace(runner, '    import torch, glob\n', '    import torch, glob\n    torch.set_num_threads(4)\n')
    snippets = {'probe_core2.py': code['CORE'] + export, 'pc_runner.py': runner}
    for name, body in snippets.items():
        compile(body, name, 'exec')
    receipt = json.loads((full.REFS / '075-mb110-c34-full-reservoir-2026-11-30.json').read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['result']['output']['sha256'] != RAW_TABLE_PIN:
        raise ValueError('Missing fixed provenance from the verified original reservoir')
    pins = receipt['package']['inputs']
    if pins['query_sha256'] != QUERY_PIN:
        raise ValueError('The original reservoir does not bind the owner-side MassBank query')
    constants = {key: globals()[key] for key in ('SOURCE', 'SOURCE_FILE', 'SOURCE_PIN', 'BRIDGE_SEAL', 'QUERIES',
                                                 'QUERY_PIN', 'CASES', 'SCANS', 'RAW_TABLE_PIN', 'CANONICAL_FORMAT')}
    constants.update({key: getattr(full, key) for key in ('RESERVOIR', 'SEAL', 'POLICY', 'LIMIT')})
    constants.update(ASSET=parity.ASSET, FOLD=native.FOLD + '/5', POPULARITY=parity.POPULARITY,
                     POOL_SHA=parity.POOL_SHA, PRIOR_HELPER_SHA=parity.PRIOR_HELPER_SHA, BIT_PIN=native.BIT_PIN,
                     CHECKPOINTS=native.CHECKPOINTS, DEPTH_FILE=depth.DEPTH_FILE, DEPTH_RECEIPT=depth.DEPTH_RECEIPT)
    runtime_full = replace(getsource(full.run), 'def run(inputs, out, pins, query_blob, snippets, env):',
                           'def run(inputs, out, pins, query, snippets, env):')
    runtime_full = replace(runtime_full, "        query = work / 'test.parquet'\n"
                           '        query.write_bytes(zlib.decompress(base64.b85decode(query_blob)))\n', '')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helpers = (native.digest, native.mounted, native.checked, blind.file_for,
               deep.checked_parquet, deep.cases_from_row_groups, canonical_table, verify_equivalence)
    runtime = '\n\n'.join((
        'import json,os,subprocess,sys\nimport pyarrow as pa\nimport pyarrow.parquet as pq\n'
        'from hashlib import file_digest,sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        *(getsource(fn) for fn in helpers),
        runtime_full, getsource(run_full),
        f'run_full(inputs,out,{bridge_ref!r},{bridge_pin!r},{pins!r},{snippets!r},{env!r},{reference!r})\n',
    ))
    datasets = (constants['ASSET'], constants['FOLD'], constants['POPULARITY'])
    package = deep.package(out, OWNER, full.SLUG, (pins['archive_ref'], bridge_ref), common, runtime,
                           (full.SEAL, full.RESERVOIR), datasets=datasets)
    return {**package, 'ref': f'{OWNER}/{full.SLUG}/2' if reference else package['ref'],
            'datasets': [parity.WHEEL, *datasets], 'bridge_seal_sha256': bridge_pin,
            'expected_parquet_sha256': RAW_TABLE_PIN, 'canonical_witness': reference}


def build_normalized(out, full_pin, full_ref=FULL_REF, reference=None):
    if not deep.pinned(full_ref, full.SLUG, full_pin) or not full_ref.startswith(OWNER + '/'):
        raise ValueError('Pass the exact completed owner-side original C34 version and seal hash')
    if bool(reference) != (full_ref == f'{OWNER}/{full.SLUG}/2'):
        raise ValueError('Owner-side /2 normalization requires the same verified independent witness')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(deep, name) for name in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')}
    constants.update(SOURCE_FILE=full.RESERVOIR, SOURCE_SEAL=full.SEAL,
                     NORMALIZED_TABLE_PIN=NORMALIZED_TABLE_PIN, CANONICAL_FORMAT=CANONICAL_FORMAT)
    helpers = (blind.checked, blind.file_for, deep.checked_parquet, deep.identity_key,
               deep.cases_from_row_groups, deep.require_blind, deep.prepare,
               canonical_table, verify_equivalence, verify_normalized)
    runtime = '\n\n'.join((
        'import json,subprocess,sys\nimport pyarrow as pa\nimport pyarrow.parquet as pq\n'
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        "from math import isfinite\nfrom pathlib import Path\nfrom time import monotonic\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(fn) for fn in helpers),
        f'prepare(inputs,out,{full_ref!r},{full_pin!r})\n'
        f'verify_normalized(inputs,out,{full_ref!r},{full_pin!r},{reference!r})\n',
    ))
    return deep.package(out, OWNER, deep.PREP_SLUG, (full_ref,), common, runtime, (deep.PREP_SEAL, deep.PREP_FILE))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('bridge', 'witness', 'full', 'normalize'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author-notebook', type=Path)
    cli.add_argument('--source-ref')
    cli.add_argument('--source-pin')
    cli.add_argument('--reference-witness', type=Path)
    cli.add_argument('--reference-witness-pin')
    args = cli.parse_args()
    if args.stage == 'bridge':
        package = build_bridge(args.out)
    elif args.stage == 'witness':
        package = build_witness(args.out)
    elif args.stage == 'full':
        if args.author_notebook is None or args.source_pin is None:
            cli.error('full requires --author-notebook and --source-pin for the bridge')
        reference = load_witness(args.reference_witness, args.reference_witness_pin)
        package = build_full(args.out, args.author_notebook, args.source_pin, args.source_ref or BRIDGE_REF, reference)
    else:
        if args.source_pin is None:
            cli.error('normalize requires --source-pin for the original C34 reservoir')
        reference = load_witness(args.reference_witness, args.reference_witness_pin)
        default = f'{OWNER}/{full.SLUG}/2' if reference else FULL_REF
        package = build_normalized(args.out, args.source_pin, args.source_ref or default, reference)
    print(json.dumps(package))
