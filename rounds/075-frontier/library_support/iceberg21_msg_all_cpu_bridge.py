"""Reconstruct the public ICEBERG msg_all artifacts in the assay owner's Kaggle workspace."""

import argparse
import inspect
import json
from pathlib import Path

import iceberg21_cpu_runtime as runtime
import iceberg21_msg_all_assets as assets


SLUG = 'enveda-075-wave17-iceberg-msg-all-cpu-bridge'
ROSTER_SLUG = 'enveda-075-wave17-msg-public-roster'
REFS = Path(__file__).resolve().parents[3] / 'data/references'
RUNTIME_IMPORTS = '''
import os
import subprocess
import tarfile
from time import monotonic
from zipfile import ZIP_STORED
'''

ROSTER_RUNNER = '''
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

out = Path('/kaggle/working')
with TemporaryDirectory(dir=out) as directory:
    raw = Path(directory) / 'MassSpecGym1.5.tsv'
    fetch(SOURCE['source'], raw, SOURCE['bytes'])
    if raw.stat().st_size != SOURCE['bytes'] or digest(raw) != SOURCE['sha256']:
        raise ValueError('Unexpected public MassSpecGym snapshot')
    csv.field_size_limit(32 * 1024 * 1024)
    with raw.open(encoding='utf-8', newline='') as handle:
        table = csv.DictReader(handle, delimiter='\\t')
        if not {'smiles', 'fold', 'adduct'} <= set(table.fieldnames):
            raise ValueError('Expected public MassSpecGym roster columns')
        structures, cohorts = set(), Counter()
        for row in table:
            if row['smiles']:
                structures.add(row['smiles'])
            cohorts[row['fold'], row['adduct']] += 1
compact = json.dumps(sorted(structures), separators=(',', ':')).encode()
(out / 'msg_public_roster_smiles.json').write_bytes(compact)
manifest = dict(status='SEALED_PUBLIC_MSG_ROSTER', source=SOURCE, unique_smiles=len(structures),
                roster_sha256=sha256(compact).hexdigest(), competition_inputs=False,
                scans_by_fold_and_adduct=[dict(fold=k[0], adduct=k[1], scans=n) for k,n in sorted(cohorts.items())])
seal = out / 'msg_public_roster_seal.json'
seal.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\\n')
print('[iceberg-roster] SEALED', digest(seal), 'structures', len(structures), flush=True)
'''


def replace_once(source, previous, replacement):
    if source.count(previous) != 1:
        raise ValueError(f'Expected one occurrence of {previous[:80]!r}')
    return source.replace(previous, replacement, 1)


def build_runtime_entry(owner, version):
    known = json.loads((REFS / '075-wave15-iceberg-msg-all-tensor-comparison-2026-12-09.json').read_bytes())
    checkpoints = [known['checkpoints'][known['roles'][kind][0]] for kind in ('generator', 'intensity')]
    verified = {'ms_pred_iceberg21_source.zip': known['source']['sha256'],
                **{row['output']: row['sha256'] for row in checkpoints}}
    asset_source = assets.RUNNER.removesuffix("stage(Path('/kaggle/working'))\n")
    if asset_source == assets.RUNNER:
        raise ValueError('Unexpected entry point in the public asset staging code')
    asset_source = replace_once(asset_source, 'def describe(', 'def describe_checkpoint(')
    asset_source = replace_once(asset_source, '**describe(path, info.filename)', '**describe_checkpoint(path, info.filename)')

    wheel_stage = inspect.getsource(runtime.stage)
    begin = wheel_stage.index('    seals = ')
    end = wheel_stage.index('    with TemporaryDirectory(dir=out)', begin)
    wheel_stage = wheel_stage[:begin] + '''    asset_dir = out
    seal = asset_dir / ASSET_SEAL
    asset_sha = describe(seal)['sha256']
    origin = json.loads(seal.read_text())
    raw_source = asset_dir / 'ms_pred_iceberg21_source.zip'
    verified = VERIFIED_ASSETS
    for name, expected in verified.items():
        if describe(asset_dir / name)['sha256'] != expected:
            raise ValueError(f'Unexpected public release bytes: {name}')

''' + wheel_stage[end:]
    wheel_stage = replace_once(wheel_stage, 'def stage(out, inputs):', 'def stage_runtime(out):')
    wheel_stage = wheel_stage.replace('fetch(', 'fetch_runtime(')
    wheel_stage = replace_once(wheel_stage, 'source_asset_seal_sha256=ASSET_PIN', 'source_asset_seal_sha256=asset_sha')
    wheel_stage = replace_once(wheel_stage, 'out / SEAL', 'out / RUNTIME_SEAL')
    runtime_fetch = replace_once(inspect.getsource(runtime.fetch), 'def fetch(', 'def fetch_runtime(')

    smoke = runtime.SMOKE
    smoke = replace_once(smoke, 'iceberg21_msg_simulation_gen.ckpt', checkpoints[0]['output'])
    smoke = replace_once(smoke, 'iceberg21_msg_simulation_inten_contr.ckpt', checkpoints[1]['output'])
    smoke = smoke.replace("'CCO'", "'OCC1OC(O)C(O)C(O)C1O'").replace('47.049141', '203.052609').replace('[M+H]+', '[M+Na]+')

    constants = dict(COMMIT=assets.COMMIT, SOURCE=assets.SOURCE, README=assets.README, RELEASE=assets.RELEASE,
                     MSG_CARD=assets.MSG_CARD, MSG_REVISION=assets.MSG_REVISION, SOURCE_PINS=assets.SOURCE_PINS,
                     SEAL=assets.SEAL, COMPARE=False, ASSET=f'{owner}/{SLUG}/{version}', ASSET_SEAL=assets.SEAL,
                     RUNTIME_SEAL=runtime.SEAL, PYTHON_NAME=runtime.PYTHON_NAME, PYTHON_URL=runtime.PYTHON_URL,
                     PYTHON_PIN=runtime.PYTHON_PIN, WHEELHOUSE=runtime.WHEELHOUSE, DIRECT_WHEELS=runtime.DIRECT_WHEELS,
                     REQUIREMENTS=runtime.REQUIREMENTS, VERIFIED_ASSETS=verified, SMOKE=smoke)
    entry = '\n\n'.join((
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        inspect.getsource(assets.digest), inspect.getsource(assets.fetch), asset_source, RUNTIME_IMPORTS,
        inspect.getsource(runtime.describe), runtime_fetch, wheel_stage,
        "out = Path('/kaggle/working')\nstage(out)\nstage_runtime(out)\n",
    ))
    return entry


def build(out, owner, roster_only, version):
    if roster_only:
        source = json.loads((REFS / '075-catalog-glacier-training-exposure-2026-11-28.json').read_bytes())['source_receipt']
        entry = '\n\n'.join((f'SOURCE = {source!r}', inspect.getsource(assets.digest),
                             inspect.getsource(assets.fetch), ROSTER_RUNNER))
    else:
        entry = build_runtime_entry(owner, version)
    slug = ROSTER_SLUG if roster_only else SLUG
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=runtime.IMAGE,
                competition_sources=[], dataset_sources=[], kernel_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='qingyu1232')
    parser.add_argument('--roster-only', action='store_true')
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    build(args.out, args.owner, args.roster_only, args.version)
