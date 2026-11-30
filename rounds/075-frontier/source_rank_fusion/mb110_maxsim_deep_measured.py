"""Mirror the already frozen anonymous MassBank acquisitions under the reservoir owner."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mb110_maxsim_deep_recall as deep
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'


def mirror(inputs, out, pins):
    require_blind(inputs)
    case_inventory({'mb110': pins}, inputs, out)
    original = json.loads((out / SPECTRA).read_bytes())['mb110']
    print(json.dumps({'mb110_case_sha256': case_digest(original)}), flush=True)


def build(out, owner, source_runtime):
    source = json.loads((REFS / '075-mb110-c34-full-reservoir-2026-11-30.json').read_bytes())
    measured = json.loads((REFS / '075-sim-pair-real-blind-2026-11-30.json').read_bytes())
    payload = measured['package']['inputs']['mb110']
    archive = source['package']['inputs']
    if ((measured['status'], measured['kernel_status']) != ('VERIFIED', 'COMPLETE')
            or measured['result']['inputs']['mb110'] != payload
            or (payload['ref'], payload['seal_sha256'], payload['query_sha256'])
            != (archive['archive_ref'], archive['archive_sha256'], archive['query_sha256'])):
        raise ValueError('The two verified MassBank source paths do not bind identical anonymous acquisitions')
    code = blind.checked(source_runtime, source['package']['runtime_sha256'])
    last = ast.parse(code).body[-1]
    if (not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call)
            or not isinstance(last.value.func, ast.Name) or last.value.func.id != 'run'
            or len(last.value.args) != 6 or ast.literal_eval(last.value.args[2]) != archive):
        raise ValueError('Reconstruct the mirror from the already pinned C34 package only')
    blob = ast.literal_eval(last.value.args[3])
    if not isinstance(blob, bytes) or not len(blob):
        raise ValueError('Pinned C34 package lacks the original anonymous acquisition payload')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    values = {key: getattr(blind, key) for key in ('FIELDS', 'SPECTRA', 'SEAL', 'POLICY')}
    values['MB_QUERY'] = blob
    helpers = (blind.checked, blind.file_for, blind.source_files, blind.original_slates, blind.payload,
               blind.acquisition, blind.case_inventory, deep.require_blind, deep.case_digest, mirror)
    runtime = '\n\n'.join((
        'import base64,csv,json,subprocess,sys,zlib\nimport pyarrow.parquet as pq\n'
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in values.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'c45_terminal_witness.py', ('molecular_formula',)),
        *(getsource(helper) for helper in helpers), f'mirror(inputs,out,{payload!r})\n',
    ))
    return deep.package(out, owner, deep.BLIND_MIRROR_SLUG, (payload['ref'],), common, runtime, (blind.SEAL, blind.SPECTRA))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=deep.OWNERS, default='qingyu1232')
    cli.add_argument('--source-runtime', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
