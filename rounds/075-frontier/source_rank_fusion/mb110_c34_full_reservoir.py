"""Export the source-exact C34 post-coarse reservoir for genuine recall evaluation."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import los_e18057_fpnet_cache as native
import mb110_v80_deep_c34_transfer as v80
import production_v80_c34_depth as depth
import production_v80_c34_depth_cpu_parity as parity
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mb110-c34-full-reservoir'
REF = f'{OWNER}/{SLUG}/1'
RESERVOIR, SEAL = 'mb110_c34_full_reservoir.parquet', 'mb110_c34_full_reservoir_seal.json'
POLICY = ('Full original C34 shortlist after the 5000 ECFP4 plus 200 popularity union, after original full fingerprint '
          'ordering and normalization. Preserve C34 original first 25 exactly and release the full authentic '
          'pool only on matching GPU head and neutral mass. No new labels, candidates or retrieval scoring.')
CASES, SCANS, LIMIT = 110, 170, 5200


def run(inputs, out, pins, query_blob, snippets, env):
    from math import isfinite
    from tempfile import TemporaryDirectory
    from time import monotonic

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('score_labels.parquet')) or any(inputs.rglob('labels.parquet')):
        raise ValueError('Use the official metric runtime and mount no held labels')
    archive = pins['archive_ref'].split('/')[1]
    seal_path = checked(mounted(inputs, 'mb110_koushik_seal.json', archive), pins['archive_sha256'])
    archive_seal = json.loads(seal_path.read_bytes())
    if (archive_seal['status'], archive_seal['queries'], archive_seal['queries_sha256']) != ('sealed', CASES, pins['query_sha256']):
        raise ValueError('The original C34 GPU run does not bind the anonymized spectra')
    stock = json.loads(checked(seal_path.with_name('pc_lists.json'), pins['pc_lists_sha256']).read_bytes())
    model = mounted(inputs, 'fpnet_0.pt', ASSET.split('/')[1], 'casmi26-v3-models').parent
    fold = checked(mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1]), CHECKPOINTS['fpnet_fold0.pt'])
    for name, pin in CHECKPOINTS.items():
        if name != 'fpnet_fold0.pt':
            checked(model / name, pin)
    for name, pin in pins['native_chemistry'].items():
        checked(model / 'code' / 'casmi' / name, pin)
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool'), POOL_SHA).parent
    for path in (pool / 'fp_bits.npy', fold.with_name('fp_bits.npy')):
        checked(path, BIT_PIN)
    prior = checked(mounted(inputs, 'aligned_public_priors.py', POPULARITY.split('/')[1]), PRIOR_HELPER_SHA).parent
    tier = mounted(inputs, 'pc_smiles.npy', POPULARITY.split('/')[1], 'casmi26-pubchem-tier').parent
    if tier.parent != prior:
        raise ValueError('The candidate and prior stores no longer align')

    with TemporaryDirectory(prefix='mb110-full-c34-', dir=out) as scratch:
        work = Path(scratch)
        query = work / 'test.parquet'
        query.write_bytes(zlib.decompress(base64.b85decode(query_blob)))
        checked(query, pins['query_sha256'])
        scans = pq.read_table(query, columns=['molecule_id', 'spectrum_id'])
        if (len(scans) != SCANS or len(set(scans['spectrum_id'].to_pylist())) != SCANS
                or len(stock) != CASES or set(scans['molecule_id'].to_pylist()) != stock.keys()):
            raise ValueError('The C34 anonymous input differs from the archived roster')
        for name, body in snippets.items():
            (work / name).write_text(body)
        runtime = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold), PYTHONHASHSEED='0',
                       NUMBA_CACHE_DIR=str(work / 'numba'), **env)
        output = work / 'pc_lists.json'
        command = [sys.executable, str(work / 'pc_runner.py'), str(model / 'code'), str(model), str(pool),
                   str(tier), str(query), str(output), '4']
        subprocess.run(command, cwd=work, env=runtime, check=True, timeout=7200)
        head = json.loads(output.read_bytes())
        receipt = json.loads((work / DEPTH_RECEIPT).read_bytes())
        extension = checked(work / DEPTH_FILE, receipt['depth_sha256'])
        expanded = json.loads(extension.read_bytes())
        if (receipt['status'] != 'exported' or receipt['limit'] != LIMIT or receipt['original_limit'] != 25
                or receipt['stock_sha256'] != digest(output) or receipt['molecules'] != CASES
                or receipt['per_query_failures'] or not stock.keys() == head.keys() == expanded.keys()):
            raise ValueError('Original C34 and the complete appended reserve failed alignment')

    schema = pa.schema([('molecule_id', pa.string()), ('rank', pa.int32()), ('smiles', pa.string()),
                        ('author_key', pa.string()), ('c34_score', pa.float64())])
    accepted, rejected = {}, {}
    with pq.ParquetWriter(out / RESERVOIR, schema, compression='zstd') as writer:
        for mid, expected in sorted(stock.items()):
            observed, deep = head[mid], expanded[mid]
            if observed['target'] != expected['target'] or deep['target'] != expected['target']:
                raise ValueError('The replayed original mass target changed')
            if (observed['pc'] != expected['pc'] or observed['pc_keys'] != expected['pc_keys']):
                rejected[mid] = 'original_gpu_head_differed'
                continue
            smiles, keys, values = (deep[k] for k in ('pc', 'pc_keys', 'pc_fz'))
            n = len(observed['pc'])
            if (smiles[:n] != observed['pc'] or keys[:n] != observed['pc_keys'] or values[:n] != observed['pc_fz']
                    or not len(smiles) == len(keys) == len(values) == len(set(keys)) <= LIMIT
                    or not all(smiles) or not all(keys) or not all(isfinite(f) for f in values)):
                raise ValueError('Deep export changed the original literal prefixes or is incomplete')
            if smiles:
                table = pa.Table.from_pydict(dict(molecule_id=[mid] * len(smiles), rank=list(range(1, len(smiles) + 1)),
                                                  smiles=smiles, author_key=keys, c34_score=values), schema=schema)
                writer.write_table(table)
            accepted[mid] = len(smiles)
    if not any(accepted.values()):
        raise ValueError('No original query passed the literal head replay check')
    seal = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, competition_submission=False,
                policy=POLICY, inputs=pins, accepted=accepted, abstained=rejected, exact_gpu_heads=len(accepted),
                maximum_original_candidates=LIMIT, candidate_count=sum(accepted.values()),
                depth_rows={n: sum(v >= n for v in accepted.values()) for n in (25, 100, 1000, 4000)},
                output={'file': RESERVOIR, 'sha256': digest(out / RESERVOIR), 'bytes': (out / RESERVOIR).stat().st_size},
                elapsed_seconds=monotonic()-started)
    (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: seal[k] for k in ('exact_gpu_heads', 'candidate_count', 'depth_rows', 'elapsed_seconds')}), flush=True)


def build(out, donor, query, owner):
    receipt = json.loads((REFS / '075-0511-mb110-native-top5-2026-11-28.json').read_bytes())
    original = json.loads((REFS / '075-mb110-v80-deep-c34-transfer-2026-11-29.json').read_bytes())
    custody = json.loads((REFS / '075-v80-official-input-custody-2026-11-28.json').read_bytes())
    if (receipt['gpu_status'] != 'COMPLETE' or receipt['cpu_status'] != 'COMPLETE' or original['status'] != 'SCORED'
            or receipt['gpu_notebook'] != v80.V80 or receipt['result']['seal_sha256'] != v80.V80_SEAL):
        raise ValueError('Expected the prior verified native MassBank GPU receipt')
    notebook = native.checked(donor, receipt['gpu_notebook_sha256']).read_bytes()
    query_pin = receipt['manifest']['output_sha256']['test.parquet']
    query_bytes = native.checked(query, query_pin).read_bytes()
    wrapper = native.literals(''.join(json.loads(notebook)['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64'], validate=True))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('Changed authored inner notebook')
    cells = json.loads(inner)['cells']
    source = ''.join(cells[34]['source'])
    if sha256(source.encode()).hexdigest() != native.CELL_PIN:
        raise ValueError('Changed authored C34 cell')
    core = native.literals(source, 'CORE', 'V17_PATCH', 'RUNNER')
    env = parity.original_environment(''.join(cells[26]['source']))
    if env['CASMI_POP_UNION'] != '200' or 'PC_N1 = 5000\n' not in core['CORE']:
        raise ValueError('The original per-query scoring budget differs')
    export = replace_once(depth.patch_selection(core['V17_PATCH']), 'len(deep_tail) >= 75:', f'len(deep_tail) >= {LIMIT - 25}:')
    runner = replace_once(depth.patch_runner(core['RUNNER']), 'limit=100, original_limit=25,', f'limit={LIMIT}, original_limit=25,')
    runner = replace_once(runner, '    import torch, glob\n', '    import torch, glob\n    torch.set_num_threads(4)\n')
    snippets = {'probe_core2.py': core['CORE']+export, 'pc_runner.py': runner}
    for name, code in snippets.items():
        compile(code, name, 'exec')
    pins = dict(archive_ref=v80.V80, archive_sha256=v80.V80_SEAL, query_sha256=query_pin,
                pc_lists_sha256=original['predict']['input_hashes']['pc_lists.json'],
                native_chemistry=native.literals((HERE.parent / 'virtual_np/score.py').read_text(), 'V3_HASHES')['V3_HASHES'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('RESERVOIR', 'SEAL', 'POLICY', 'CASES', 'SCANS', 'LIMIT')}
    constants.update(ASSET=parity.ASSET, FOLD=native.FOLD + '/5', POPULARITY=parity.POPULARITY,
                     POOL_SHA=parity.POOL_SHA, PRIOR_HELPER_SHA=parity.PRIOR_HELPER_SHA, BIT_PIN=native.BIT_PIN,
                     CHECKPOINTS=native.CHECKPOINTS, DEPTH_FILE=depth.DEPTH_FILE, DEPTH_RECEIPT=depth.DEPTH_RECEIPT)
    datasets = [constants[k] for k in ('ASSET', 'FOLD', 'POPULARITY')] + [parity.WHEEL]
    for ref in datasets:
        name, version = ref.rsplit('/', 1)
        if custody['catalog_observation']['dataset_versions'][name]['version'] != int(version):
            raise ValueError('Changed pinned C34 asset')
    query_blob = base64.b85encode(zlib.compress(query_bytes, 9))
    runtime = '\n\n'.join((
        "import base64,json,os,subprocess,sys,zlib\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        *(getsource(fn) for fn in (native.digest, native.mounted, native.checked, run)),
        f'run(inputs,out,{pins!r},{query_blob!r},{snippets!r},{env!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[v80.V80],
                    competition_sources=[], dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f"{metadata['id']}/1", policy=POLICY, inputs=pins, outputs=[SEAL, RESERVOIR], mounts=metadata['kernel_sources'],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ('out', 'donor', 'query'):
        cli.add_argument('--' + flag, type=Path, required=True)
    cli.add_argument('--owner', default=OWNER, choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'))
    print(json.dumps(build(**vars(cli.parse_args()))))
