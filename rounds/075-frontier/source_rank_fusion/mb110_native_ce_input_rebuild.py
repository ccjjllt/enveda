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


def run_full(inputs, out, bridge_ref, bridge_pin, pins, code, env):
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
    if ((receipt['candidate_count'], receipt['exact_gpu_heads']) != (355534, 101)
            or receipt['output']['sha256'] != RAW_TABLE_PIN):
        raise ValueError('Full C34 output differs from the independently verified reservoir')
    print(json.dumps(dict(status='reproduced', parquet_sha256=RAW_TABLE_PIN, seal_sha256=digest(receipt_path))), flush=True)


def verify_normalized(out):
    path = out / PREP_SEAL
    raw = path.read_bytes()
    seal = json.loads(raw)
    if (seal['totals'] != dict(original=355534, normalized=355534, invalid=0, aliases=0)
            or seal['output']['sha256'] != NORMALIZED_TABLE_PIN):
        raise ValueError('Normalized candidate rows differ from the independently verified reservoir')
    print(json.dumps(dict(status='reproduced', parquet_sha256=NORMALIZED_TABLE_PIN,
                          seal_sha256=sha256(raw).hexdigest())), flush=True)


def build_full(out, author_notebook, bridge_pin, bridge_ref=BRIDGE_REF):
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
                                                 'QUERY_PIN', 'CASES', 'SCANS', 'RAW_TABLE_PIN')}
    constants.update({key: getattr(full, key) for key in ('RESERVOIR', 'SEAL', 'POLICY', 'LIMIT')})
    constants.update(ASSET=parity.ASSET, FOLD=native.FOLD + '/5', POPULARITY=parity.POPULARITY,
                     POOL_SHA=parity.POOL_SHA, PRIOR_HELPER_SHA=parity.PRIOR_HELPER_SHA, BIT_PIN=native.BIT_PIN,
                     CHECKPOINTS=native.CHECKPOINTS, DEPTH_FILE=depth.DEPTH_FILE, DEPTH_RECEIPT=depth.DEPTH_RECEIPT)
    runtime_full = replace(getsource(full.run), 'def run(inputs, out, pins, query_blob, snippets, env):',
                           'def run(inputs, out, pins, query, snippets, env):')
    runtime_full = replace(runtime_full, "        query = work / 'test.parquet'\n"
                           '        query.write_bytes(zlib.decompress(base64.b85decode(query_blob)))\n', '')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    runtime = '\n\n'.join((
        'import json,os,subprocess,sys\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        *(getsource(fn) for fn in (native.digest, native.mounted, native.checked, blind.file_for)),
        runtime_full, getsource(run_full), f'run_full(inputs,out,{bridge_ref!r},{bridge_pin!r},{pins!r},{snippets!r},{env!r})\n',
    ))
    datasets = (constants['ASSET'], constants['FOLD'], constants['POPULARITY'])
    package = deep.package(out, OWNER, full.SLUG, (pins['archive_ref'], bridge_ref), common, runtime,
                           (full.SEAL, full.RESERVOIR), datasets=datasets)
    return {**package, 'datasets': [parity.WHEEL, *datasets], 'bridge_seal_sha256': bridge_pin,
            'expected_parquet_sha256': RAW_TABLE_PIN}


def build_normalized(out, full_pin, full_ref=FULL_REF):
    if not deep.pinned(full_ref, full.SLUG, full_pin) or not full_ref.startswith(OWNER + '/'):
        raise ValueError('Pass the exact completed owner-side original C34 version and seal hash')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(deep, name) for name in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')}
    constants.update(SOURCE_FILE=full.RESERVOIR, SOURCE_SEAL=full.SEAL, NORMALIZED_TABLE_PIN=NORMALIZED_TABLE_PIN)
    helpers = (blind.checked, blind.file_for, deep.checked_parquet, deep.identity_key,
               deep.cases_from_row_groups, deep.require_blind, deep.prepare, verify_normalized)
    runtime = '\n\n'.join((
        'import json,subprocess,sys\nimport pyarrow as pa\nimport pyarrow.parquet as pq\n'
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        "from math import isfinite\nfrom pathlib import Path\nfrom time import monotonic\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(fn) for fn in helpers), f'prepare(inputs,out,{full_ref!r},{full_pin!r})\nverify_normalized(out)\n',
    ))
    return deep.package(out, OWNER, deep.PREP_SLUG, (full_ref,), common, runtime, (deep.PREP_SEAL, deep.PREP_FILE))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('bridge', 'full', 'normalize'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author-notebook', type=Path)
    cli.add_argument('--source-ref')
    cli.add_argument('--source-pin')
    args = cli.parse_args()
    if args.stage == 'bridge':
        package = build_bridge(args.out)
    elif args.stage == 'full':
        if args.author_notebook is None or args.source_pin is None:
            cli.error('full requires --author-notebook and --source-pin for the bridge')
        package = build_full(args.out, args.author_notebook, args.source_pin, args.source_ref or BRIDGE_REF)
    else:
        if args.source_pin is None:
            cli.error('normalize requires --source-pin for the original C34 reservoir')
        package = build_normalized(args.out, args.source_pin, args.source_ref or FULL_REF)
    print(json.dumps(package))
