"""Export blind NP60 C34 reserve rows that reproduce the archived first 25 identities."""

import argparse
import base64
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import los_np60_fpnet_cache as np60
import production_v80_c34_depth_cpu_parity as parity
from production_v80_c34_depth import patch_selection


SLUG = 'enveda-075-np60-c34-reserve-export'
ARCHIVE = np60.C34
ARCHIVE_SEAL = np60.C34_SEAL
ORIGINAL_PC_SHA = np60.C34_LISTS
QUERY_SHA = np60.QUERY_PIN
CASES = np60.CASES
SCANS = np60.SCANS
N_BITS = np60.native.N_BITS
ASSET = parity.ASSET
POPULARITY = parity.POPULARITY
FOLD = np60.native.FOLD + '/5'
WHEEL = parity.WHEEL
POOL_SHA = parity.POOL_SHA
PRIOR_HELPER_SHA = parity.PRIOR_HELPER_SHA
CACHE = 'jiyujia/' + np60.SLUG + '/1'
CACHE_SEAL = np60.SEAL
CACHE_ARRAY = np60.ARRAY
DEPTH = 'np60_pc_depth.json'
SEAL = 'np60_c34_reserve_export_seal.json'
FIELDS = ('pc', 'pc_fz', 'pc_keys')


def content_bytes(value):
    return (json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(',', ':')) + '\n').encode()


def load_cache(job, archive, external_pin):
    import numpy as np

    seal_path = unique_input(CACHE_SEAL, CACHE) if external_pin else job / CACHE_SEAL
    pin = digest(seal_path)
    if external_pin and pin != external_pin:
        raise ValueError('The mounted NP60 cache seal differs')
    seal = json.loads(seal_path.read_bytes())
    expected = dict(archive=ARCHIVE, archive_seal_sha256=ARCHIVE_SEAL, lists_sha256=ORIGINAL_PC_SHA,
                    query_sha256=QUERY_SHA, donor_notebook_sha256=DONOR_PIN, native_cell_sha256=CELL_PIN,
                    ordered_bits_sha256=BIT_PIN, checkpoints=CHECKPOINTS)
    if (seal['status'] != 'sealed' or seal['device'] != 'cpu' or seal['cases'] != CASES or seal['scans'] != SCANS
            or seal['vector_dtype'] != 'float32' or seal['vector_shape'] != [CASES, N_BITS]
            or any(seal['source'].get(key) != value for key, value in expected.items())):
        raise ValueError('The NP60 cache does not bind the original FPNet inputs')
    with np.load(bind(seal_path.with_name(CACHE_ARRAY), seal['logits_sha256']), allow_pickle=False) as arr:
        ids, logits, targets, bits = (arr[key] for key in ('molecule_id', 'logits', 'target_mass', 'selected_raw_bits'))
    ids = ids.tolist()
    if (len(ids) != CASES or len(set(ids)) != CASES or set(ids) != archive.keys()
            or logits.shape != (CASES, N_BITS) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or targets.shape != (CASES,) or not all(value == archive[mid]['target'] > 0
                                                   for mid, value in zip(ids, targets, strict=True))
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or (bits < 0).any()
            or len(np.unique(bits)) != len(bits)):
        raise ValueError('The cached NP60 query roster, mass or fingerprint bits differ')
    return [(mid, float(target), vector) for mid, target, vector in zip(ids, targets, logits, strict=True)], bits, seal, pin


def choose_depth(native, returned):
    """Preserve archived head scores after independently confirming the exact CPU head order."""
    from math import isfinite

    mid, smiles, scores, keys, diag = returned
    original = native[mid]
    n = len(original['pc'])
    if not (len(original['pc_fz']) == len(original['pc_keys']) == n <= 25
            and len(set(original['pc_keys'])) == n and all(isfinite(x) for x in original['pc_fz'])):
        raise ValueError(f'Invalid archived NP60 candidate fields for {mid}')
    if not (len(smiles) == len(scores) == len(keys) == len(set(keys)) <= 25
            and all(isfinite(x) for x in scores)):
        raise ValueError(f'Invalid replayed NP60 head for {mid}')
    exact = smiles == original['pc'] and keys == original['pc_keys']
    report = dict(exact_head=exact, archived_count=n, cpu_count=len(keys),
                  archived_head_sha256=sha256(content_bytes([original['pc'], original['pc_keys']])).hexdigest(),
                  cpu_head_sha256=sha256(content_bytes([smiles, keys])).hexdigest(),
                  common_head_identities=len(set(keys) & set(original['pc_keys'])), exported=0)
    if not exact:
        return None, dict(report, reason='archived_head_changed')
    report['head_score_max_abs_error'] = max((abs(x-y) for x, y in zip(scores, original['pc_fz'], strict=True)), default=0.)
    tail = diag.get('depth_tail', ())
    if diag.get('depth_tail_failed'):
        return None, dict(report, reason='tail_selection_failed')
    if not len(tail):
        return None, dict(report, reason='no_tail')
    if n != 25 or len(tail) > 75:
        raise ValueError(f'Unexpected NP60 depth budget for {mid}')
    depth = {key: original[key] + [row[i] for row in tail] for i, key in enumerate(FIELDS)}
    if (len(set(depth['pc_keys'])) != len(depth['pc_keys']) or len(set(depth['pc'])) != len(depth['pc'])
            or not all(isfinite(x) for x in depth['pc_fz'])):
        raise ValueError(f'Invalid replayed NP60 tail for {mid}')
    return dict(**depth, target=original['target']), dict(report, exported=len(tail), reason='exported')


def export(job, selector, runtime, source_pins, v4, external_pin, workers):
    from collections import Counter
    import multiprocessing as mp
    from time import monotonic
    from types import ModuleType

    from rdkit import rdBase

    began = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required')
    archive_seal = bind(unique_input('np60_koushik_seal.json', ARCHIVE), ARCHIVE_SEAL)
    receipt = json.loads(archive_seal.read_bytes())
    if (receipt['status'], receipt['queries'], receipt['queries_sha256']) != ('sealed', CASES, QUERY_SHA):
        raise ValueError('The original GPU archive does not bind the original 60 NP60 queries')
    for name, pin in source_pins.items():
        bind(archive_seal.parent / name, pin)
    archive = json.loads(archive_seal.with_name('pc_lists.json').read_bytes())
    tasks, bits, cache, cache_pin = load_cache(job, archive, external_pin)
    worker_args, priors, row_counts = inputs_for_worker(dict(seal=cache), bits)
    os.environ.update(runtime['popularity_env'], CASMI_POP_DIR=str(priors))
    method = ModuleType('np60_authored_selector')
    exec(selector, method.__dict__)
    method.init_worker(*worker_args)
    depth, summaries = {}, {}
    # The authenticated notebook also uses fork with one query per worker task.
    def collect(result):
        mid = result[0]
        tail, record = choose_depth(archive, result)
        summaries[mid] = record
        if tail is not None:
            depth[mid] = tail
        if len(summaries) % 10 == 0 or len(summaries) == CASES:
            print(f'C34 replay {len(summaries)}/{CASES}, exported {len(depth)}', flush=True)

    # Register the reconstructed module so multiprocessing can pickle its original top-level function.
    sys.modules[method.__name__] = method
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for row in pool.imap_unordered(method.probe_one, tasks, chunksize=1):
                collect(row)
    finally:
        sys.modules.pop(method.__name__, None)
    if summaries.keys() != archive.keys():
        raise ValueError('The reserve pass lost original NP60 query IDs')
    depth_pin = content_bytes(dict(sorted(depth.items())))
    (job / DEPTH).write_bytes(depth_pin)
    report = dict(status='sealed', archive_ref=ARCHIVE, archive_seal_sha256=ARCHIVE_SEAL,
                  original_pc_sha256=ORIGINAL_PC_SHA, query_sha256=QUERY_SHA, depth_sha256=sha256(depth_pin).hexdigest(),
                  cases=CASES, exact_head_cases=sum(r['exact_head'] for r in summaries.values()),
                  exported_cases=len(depth), tail_candidates=sum(r['exported'] for r in summaries.values()),
                  depth_limit=100, no_labels=True, source_pins=source_pins, v4_replay=v4,
                  cache_ref=CACHE if external_pin else None, cache_seal_sha256=cache_pin,
                  cache_array_sha256=cache['logits_sha256'], raw_fz_cpu_gpu_error=cache['c34_raw_fz_audit'],
                  runtime=dict(**runtime, device='cpu', rdkit=rdBase.rdkitVersion, workers=workers,
                               candidates_by_store=row_counts, seconds=round(monotonic()-began, 2)),
                  rows=dict(sorted(summaries.items())), counts=dict(Counter(row['reason'] for row in summaries.values())),
                  scope='CPU FPNet replay. Export only literal and official-key exact heads. Archived head scores are retained; '
                        'CPU scores for the new tail can differ from GPU autocast. Rows without exact head parity abstain.')
    (job / SEAL).write_bytes(content_bytes(report))
    print(f"NP60 C34 exact heads {report['exact_head_cases']}/{CASES}, tails {report['tail_candidates']}", flush=True)


def existing_receipts():
    root = parity.ROOT / 'data/references'

    def load(name):
        return json.loads((root / name).read_bytes())

    np60.verify_receipts()
    head = load('075-np60-main-head-consensus-2026-11-28.json')
    fr = load('075-0511-np60-fr-transfer-2026-11-28.json')
    reply = load('075-npx-vt-c41-joint-2026-11-28.json')
    v4 = reply['prediction_seal']
    custody = load('075-v80-official-input-custody-2026-11-28.json')['catalog_observation']['dataset_versions']
    if (head['parent'] != ARCHIVE or head['parent_seal_sha256'] != ARCHIVE_SEAL or head['prediction_status'] != 'COMPLETE'
            or fr['gpu_input'] != ARCHIVE or fr['planner_receipt']['source_seal_sha256'] != ARCHIVE_SEAL
            or reply['predict_status'] != 'COMPLETE' or v4['cases']['np60'] != CASES
            or v4['source_pins']['np60']['gpu_ref'] != ARCHIVE or v4['source_pins']['np60']['gpu_seal'] != ARCHIVE_SEAL
            or any(custody[ref.rsplit('/', 1)[0]]['version'] != int(ref.rsplit('/', 1)[1])
                   for ref in (ASSET, POPULARITY, FOLD, WHEEL))):
        raise ValueError('NP60 evidence does not bind the same released assets and original benchmark')
    sources = dict(head['archive']['source_sha256'])
    for name, digest in fr['planner_receipt']['source_input_sha256'].items():
        if sources.get(name, digest) != digest:
            raise ValueError(f'Conflicting archive provenance: {name}')
        sources[name] = digest
    replay = dict(ref=reply['predict'], seal='npx_vt_c41_joint_seal.json', seal_sha256=reply['prediction_seal_sha256'],
                  predictions='npx_vt_c41_joint_predictions.json', prediction_sha256=v4['prediction_sha256'],
                  cohort='np60', arm='joint_unrestricted', protection='actions.np60[query].protected')
    return sources, replay


def donor_selector(donor):
    book = json.loads(np60.native.checked(donor, np60.DONOR_PIN).read_bytes())
    outer = np60.native.literals(''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    raw = zlib.decompress(base64.b64decode(outer['FROZEN_B64'], validate=True))
    if sha256(raw).hexdigest() != outer['FROZEN_SHA256']:
        raise ValueError('The original NP60 embedded notebook changed')
    cells = json.loads(raw)['cells']
    source = ''.join(cells[34]['source'])
    if sha256(source.encode()).hexdigest() != np60.native.CELL_PIN:
        raise ValueError('The NP60 donor has a different C34 selector')
    parts = np60.native.literals(source, 'CORE', 'V17_PATCH')
    if parts['CORE'].count('K = 25\n') != 1:
        raise ValueError('The original C34 candidate cap changed')
    selector = parts['CORE'] + patch_selection(parts['V17_PATCH'])
    compile(selector, SLUG + ':selector', 'exec')
    env = parity.original_environment(''.join(cells[26]['source']))
    runtime = dict(datasets=[ASSET, POPULARITY, WHEEL, FOLD], original_inner_sha256=outer['FROZEN_SHA256'],
                   selector_sha256=sha256(selector.encode()).hexdigest(), popularity_env=env)
    return selector, runtime


def build(donor, out, cache_seal_sha256=None, workers=4):
    if not 1 <= workers <= 4:
        raise ValueError('Use up to the four workers in the frozen NP60 C34 invocation')
    if cache_seal_sha256 is not None and (len(cache_seal_sha256) != 64
                                          or set(cache_seal_sha256) - set('0123456789abcdef')):
        raise ValueError('Supply the exact completed NP60 cache seal SHA-256')
    source_pins, v4 = existing_receipts()
    selector, runtime = donor_selector(donor)
    env = ("import os\nfrom hashlib import sha256\n"
           "for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[key]='1'\n")
    with TemporaryDirectory(prefix='np60-cache-build-') as directory:
        staging = Path(directory)
        np60.build(donor, staging)
        cache_source = (staging / 'run.py').read_text()
        meta = json.loads((staging / 'kernel-metadata.json').read_bytes())
    if cache_seal_sha256 is not None:
        cache_source = np60.replace_once(cache_source, '\ncapture(inputs,work)\n', '\n')
    constants = {key: globals()[key] for key in ('ARCHIVE', 'ARCHIVE_SEAL', 'ORIGINAL_PC_SHA', 'QUERY_SHA',
                 'ASSET', 'POPULARITY', 'POOL_SHA', 'PRIOR_HELPER_SHA', 'CACHE', 'CACHE_SEAL', 'CACHE_ARRAY',
                 'DEPTH', 'SEAL', 'FIELDS', 'N_BITS', 'CASES', 'SCANS')}
    code = '\n\n'.join((env + cache_source, '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                         *(getsource(fn) for fn in (parity.unique_input, parity.bind, parity.inputs_for_worker,
                                                    content_bytes, load_cache, choose_depth, export)),
                         f'export(work,{selector!r},{runtime!r},{source_pins!r},{v4!r},{cache_seal_sha256!r},{workers})')) + '\n'
    compile(code, SLUG, 'exec')
    datasets = [ASSET, POPULARITY, WHEEL] + ([] if cache_seal_sha256 else [FOLD])
    mounts = [ARCHIVE] + ([CACHE] if cache_seal_sha256 else [])
    meta.update(id='jiyujia/' + SLUG, title=SLUG, kernel_sources=mounts, dataset_sources=datasets)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(code.encode()).hexdigest(), source_bytes=len(code.encode()),
                kernel_sources=mounts, dataset_sources=datasets, artifacts=[DEPTH, SEAL], v4=v4)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--donor', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--cache-seal-sha256')
    cli.add_argument('--workers', type=int, default=4)
    print(json.dumps(build(**vars(cli.parse_args()))))
