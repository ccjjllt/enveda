"""Measure how many new metric candidates can enter C34 at its existing fingerprint budget."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import los_e18057_fpnet_cache as native
import mb110_v80_deep_c34_score as labels
import mb110_v80_deep_c34_transfer as v80
import production_v80_c34_depth_cpu_parity as parity
from production_npx import replace_once
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-c34-distinct-coarse'
OWNER = 'jiyujia'
BLIND_REF = f'{OWNER}/{SLUG}/1'
CASES, SCANS, COARSE, POP = 110, 170, 5000, 200
SEAL = 'mb110_c34_distinct_coarse_seal.json'
BLIND_ROWS = 'mb110_c34_distinct_coarse_rows.json'
GRADE = 'mb110_c34_distinct_coarse_score.json'
GRADE_ROWS = 'mb110_c34_distinct_coarse_score_rows.json'
STOCK_TABLE = 'pc_lists.json'
STOCK_SEAL = 'mb110_koushik_seal.json'
POLICY = (
    'Same authored C34 neutral window and ECFP4 scores before full fingerprints. Keep each first literal '
    'by coarse score within the original exact-partition membership, with the authored partition order as tie-break. '
    'Keep the same authored popularity-union literals. Refill in descending original ECFP4 score outside '
    'the original partition, with storage order as tie-break, by first previously unseen author-normalized key. '
    'Do not exceed the original full-fingerprint row count; abstain if the original partition has no cutoff '
    'or the replayed original 25 do not match the original GPU archive. Only enumerate unscored new identities. '
    'Preserve the full list and original ranking; no predicted performance is implied by the coverage ceiling.'
)


def census_partition(smis, scores, ok, partition, union, popularity, n1, normalize, pool):
    from time import perf_counter

    began = perf_counter()
    report = dict(window=len(smis), valid_morgan=int(ok.sum()), coarse=n1, union=len(union),
                  popularity=len(popularity), duplicates=0, invalid=0, retained=0, keyed=0,
                  full_rows=len(union), refill=0, new=[], census_seconds=0.)
    if report['valid_morgan'] <= n1:
        report['reason'] = 'no_coarse_cutoff'
        return report

    keys = {}

    def get_key(i):
        literal = smis[i]
        if literal not in keys:
            keys[literal] = normalize(literal)
        return keys[literal]

    rank = partition[np.argsort(-scores[partition], kind='stable')]
    chosen, seen = set(), set()
    for i in rank:
        key = get_key(i)
        if key is None:
            report['invalid'] += 1
        elif key in seen:
            report['duplicates'] += 1
        else:
            chosen.add(int(i))
            seen.add(key)
    report['retained'] = len(chosen)
    full = chosen | set(popularity)
    initial = set(map(int, partition))
    if len(chosen) < n1:
        original_keys = {get_key(i) for i in union}
        for i in np.argsort(-scores, kind='stable'):
            if not ok[i] or len(chosen) == n1:
                break
            if i in initial or (i not in full and len(full) == len(union)):
                continue
            key = get_key(i)
            if key is None or key in seen:
                continue
            seen.add(key)
            chosen.add(int(i))
            full.add(int(i))
            if key not in original_keys and key not in pool:
                report['new'].append([smis[i], key])
    report.update(full_rows=len(full), refill=len(chosen) - report['retained'], keyed=len(keys),
                  census_seconds=round(perf_counter() - began, 4), reason='scanned')
    if (len(full) > len(union) or len(chosen) != len(seen) or len(chosen) > n1
            or not len(report['new']) <= report['refill'] <= n1 - report['retained']
            or report['retained'] + report['duplicates'] + report['invalid'] != n1):
        raise ValueError('C34 coarse census did not preserve the original fingerprint budget')
    return report


def write_json(path, value):
    raw = (json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def blind(inputs, out, pins, query_blob, snippets, env):
    from math import isfinite
    from tempfile import TemporaryDirectory
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('score_labels.parquet')) or any(inputs.rglob('labels.parquet')):
        raise ValueError('Require the official metric RDKit and an input without evaluation labels')
    archive_ref = pins['archive_ref'].split('/')[1]
    seal = checked(mounted(inputs, STOCK_SEAL, archive_ref), pins['archive_seal_sha256'])
    receipt = json.loads(seal.read_bytes())
    if (receipt['status'], receipt['queries'], receipt['queries_sha256']) != ('sealed', CASES, pins['query_sha256']):
        raise ValueError('The archived C34 stock must bind the original MassBank anonymous input')
    stock = json.loads(checked(seal.with_name(STOCK_TABLE), pins['stock_sha256']).read_bytes())
    model = mounted(inputs, 'fpnet_0.pt', ASSET.split('/')[1], 'casmi26-v3-models').parent
    fold = checked(mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1]), CHECKPOINTS['fpnet_fold0.pt'])
    for name, pin in CHECKPOINTS.items():
        if name != 'fpnet_fold0.pt':
            checked(model / name, pin)
    for name, pin in pins['native_chemistry'].items():
        checked(model / 'code' / 'casmi' / name, pin)
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool'), POOL_SHA).parent
    for bit_path in (pool / 'fp_bits.npy', fold.with_name('fp_bits.npy')):
        checked(bit_path, BIT_PIN)
    prior = checked(mounted(inputs, 'aligned_public_priors.py', POPULARITY.split('/')[1]), PRIOR_HELPER_SHA).parent
    tier = mounted(inputs, 'pc_smiles.npy', POPULARITY.split('/')[1], 'casmi26-pubchem-tier').parent
    if tier.parent != prior:
        raise ValueError('The authentic candidates and aligned prior stores have departed')
    with TemporaryDirectory(prefix='mb110-c34-census-', dir=out) as scratch:
        job = Path(scratch)
        (job / 'test.parquet').write_bytes(zlib.decompress(base64.b85decode(query_blob)))
        query = checked(job / 'test.parquet', pins['query_sha256'])
        table = pq.read_table(query, columns=['molecule_id', 'spectrum_id'])
        if len(table) != SCANS or len(set(table['spectrum_id'].to_pylist())) != SCANS or len(stock) != CASES \
                or set(table['molecule_id'].to_pylist()) != stock.keys():
            raise ValueError('MassBank blind scan and authentic candidate rosters differ')
        for filename, code in snippets.items():
            (job / filename).write_text(code)
        runtime = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold), PYTHONHASHSEED='0',
                       NUMBA_CACHE_DIR=str(job / 'numba'), **env)
        output = job / 'stock_with_census.json'
        command = [sys.executable, str(job / 'pc_runner.py'), str(model / 'code'), str(model), str(pool),
                   str(tier), str(query), str(output), '4']
        subprocess.run(command, cwd=job, env=runtime, check=True, timeout=7200)
        rows = json.loads(output.read_bytes())

    if rows.keys() != stock.keys():
        raise ValueError('The authentic worker missed an original MassBank query')
    result = {}
    for mid, row in sorted(rows.items()):
        original = stock[mid]
        same = row['pc'] == original['pc'] and row['pc_keys'] == original['pc_keys']
        if not isfinite(row['target']) or row['target'] != original['target']:
            raise ValueError(f'The author did not replay the same neutral mass at {mid}')
        diagnostic = row.pop('coarse_census')
        if diagnostic is None:
            if row['pc'] or original['pc']:
                raise ValueError(f'The selector skipped a nonempty C34 head at {mid}')
            diagnostic = dict(reason='no_valid_coarse', new=[])
        if not same:
            diagnostic.update(reason='author_head_parity_failed', new=[])
        result[mid] = dict(**diagnostic, author_head_exact=same)
    rows_pin = write_json(out / BLIND_ROWS, result)
    summary = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, new_full_fingerprint_requests=0,
                   competition_submission=False, policy=POLICY, pins=pins, rows_sha256=rows_pin,
                   original_head_exact=sum(row['author_head_exact'] for row in result.values()),
                   activations=sum(bool(row['new']) for row in result.values()),
                   new_eligible_candidates=sum(len(row['new']) for row in result.values()),
                   scanned=sum(row['reason'] == 'scanned' for row in result.values()),
                   census_seconds=sum(row.get('census_seconds', 0.) for row in result.values()),
                   seconds=round(monotonic()-started, 3), device='CPU')
    write_json(out / SEAL, summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def score(inputs, out, prediction_pin, pins, stock_control):
    seal = mounted(inputs, BLIND_REF, SEAL)
    report = json.loads(checked(seal, prediction_pin))
    if ((report['status'], report['cases'], report['scans']) != ('sealed', CASES, SCANS)
            or report['no_labels'] is not True or report['competition_submission'] is not False
            or report['policy'] != POLICY or report['pins'] != pins or report['new_full_fingerprint_requests']):
        raise ValueError('Independent scoring requires the exact label-free budget census')
    rows = json.loads(checked(seal.with_name(BLIND_ROWS), report['rows_sha256']))
    source = mounted(inputs, LABEL_REF, 'labels.parquet').parent
    independently_held = label_data(source)
    identify = identity_function()
    output = {}
    for label in independently_held:
        mid = label['molecule_id']
        r, provider, scaffold = stock_control[mid]
        row = rows[mid]
        truth = identify(label['truth_smiles'])
        if (truth is None or truth[0] != label['candidate_id'] or (provider, scaffold) != (label['source'], label['scaffold'])
                or (not row['author_head_exact'] and row['new']) or not len(row['new']) <= row.get('refill', 0)
                or len({key for _, key in row['new']}) != len(row['new'])):
            raise ValueError(f'The original metric, exposure or effective slot accounting differs at {mid}')
        added = [i for i, (smiles, _) in enumerate(row['new'], 1) if identify(smiles) == truth]
        output[mid] = dict(stock_rank=r, source=provider, scaffold=scaffold, exact=row['author_head_exact'],
                           recommendation_count=len(row['new']), new_truth=bool(added), best_coarse_refill=added[0] if added else 0)
    if output.keys() != rows.keys() or output.keys() != stock_control.keys() or len(output) != CASES:
        raise ValueError('Kaggle blind data and original official metric label roster differ')
    newly_covered = [mid for mid, r in output.items() if not r['stock_rank'] and r['new_truth']]
    result = dict(status='scored', cases=CASES, competition_submission=False, prediction_ref=BLIND_REF,
                  prediction_seal_sha256=prediction_pin, policy=POLICY, original_head_exact=report['original_head_exact'],
                  original_full_budget=True, new_truth_at_coarse=sum(r['new_truth'] for r in output.values()),
                  new_original_stock_misses_at_coarse=newly_covered, max_if_promoted1=len(newly_covered) / CASES,
                  max_if_tail_only=len(newly_covered) / (21 * CASES),
                  scope='Coverage ceiling only. No proposed-fingerprint or terminal-score result.',
                  result_rows_sha256=write_json(out / GRADE_ROWS, output))
    write_json(out / GRADE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, donor=None, query=None, prediction_pin=None):
    stock = json.loads((REFS / '075-0511-mb110-native-top5-2026-11-28.json').read_bytes())
    archive = json.loads((REFS / '075-mb110-v80-deep-c34-transfer-2026-11-29.json').read_bytes())
    custody = json.loads((REFS / '075-v80-official-input-custody-2026-11-28.json').read_bytes())
    v3 = native.literals((HERE.parent / 'virtual_np/score.py').read_text(), 'V3_HASHES')['V3_HASHES']
    if (stock['gpu_status'] != 'COMPLETE' or stock['cpu_status'] != 'COMPLETE' or archive['status'] != 'SCORED'
            or stock['author_version'] != 'koushikrudra/lb-0-511-casmi-v80/1' or stock['gpu_notebook'] != v80.V80
            or stock['result']['seal_sha256'] != v80.V80_SEAL or stock['manifest']['molecule_count'] != CASES
            or stock['manifest']['spectrum_count'] != SCANS or archive['predict']['stock_seal_sha256'] != v80.V80_SEAL):
        raise ValueError('Expected the exact authenticated MassBank GPU and scoring receipts')
    pins = dict(archive_ref=v80.V80, archive_seal_sha256=v80.V80_SEAL, notebook_sha256=stock['gpu_notebook_sha256'],
                query_sha256=stock['manifest']['output_sha256']['test.parquet'],
                stock_sha256=archive['predict']['input_hashes'][STOCK_TABLE], native_chemistry=v3)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('BLIND_REF', 'CASES', 'SCANS', 'SEAL', 'BLIND_ROWS', 'GRADE',
                                         'GRADE_ROWS', 'STOCK_TABLE', 'STOCK_SEAL', 'POLICY')}
    wheel = parity.WHEEL
    if stage == 'blind':
        raw_donor = native.checked(donor, pins['notebook_sha256']).read_bytes()
        query_raw = native.checked(query, pins['query_sha256']).read_bytes()
        wrap = native.literals(''.join(json.loads(raw_donor)['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
        raw_inner = zlib.decompress(base64.b64decode(wrap['FROZEN_B64'], validate=True))
        if sha256(raw_inner).hexdigest() != wrap['FROZEN_SHA256']:
            raise ValueError('The authored MassBank inner notebook differs')
        cells = json.loads(raw_inner)['cells']
        cell = ''.join(cells[34]['source'])
        if sha256(cell.encode()).hexdigest() != native.CELL_PIN:
            raise ValueError('The archived original v80 C34 source changed')
        core = native.literals(cell, 'CORE', 'V17_PATCH', 'RUNNER')
        env = parity.original_environment(''.join(cells[26]['source']))
        if env['CASMI_POP_UNION'] != str(POP) or core['CORE'].count(f'PC_N1 = {COARSE}\n') != 1:
            raise ValueError('The original coarse/popularity budget is different')
        injection1 = '    use_pop = (\'ls\' in _W) and _POP_LAM > 0\n'
        source = replace_once(core['V17_PATCH'], injection1, '    coarse_top = top1\n    popular = []\n' + injection1)
        loop = '        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])\n'
        source = replace_once(source, loop, '        popular = np.argpartition(-pp, ku - 1)[:ku]\n'
                              '        top1 = np.union1d(top1, popular)\n')
        injection2 = "    bits = _W['bits']\n"
        source = replace_once(source, injection2, '    diag[\'coarse_census\'] = census_partition(\n'
                              '        smis, sc1, ok, coarse_top, top1, popular, n1, chem.score_key, _W[\'pool_keys\'])\n'
                              + injection2)
        runner = replace_once(core['RUNNER'], '    import torch, glob\n', '    import torch, glob\n    torch.set_num_threads(4)\n')
        runner = replace_once(runner, 'promotion_evidence=d.get(\'promotion_evidence\', {}), **extra[mid])',
                              'promotion_evidence=d.get(\'promotion_evidence\', {}), coarse_census=d.get(\'coarse_census\'), **extra[mid])')
        snippets = {'probe_core2.py': core['CORE'] + '\n\n' + getsource(census_partition) + source, 'pc_runner.py': runner}
        for filename, code in snippets.items():
            compile(code, filename, 'exec')
        constants.update(ASSET=parity.ASSET, FOLD=native.FOLD + '/5', POPULARITY=parity.POPULARITY,
                         PRIOR_HELPER_SHA=parity.PRIOR_HELPER_SHA, POOL_SHA=parity.POOL_SHA,
                         CHECKPOINTS=native.CHECKPOINTS, BIT_PIN=native.BIT_PIN)
        datasets = [constants[k] for k in ('ASSET', 'FOLD', 'POPULARITY')] + [wheel]
        if any(custody['catalog_observation']['dataset_versions'][v.rsplit('/', 1)[0]]['version']
               != int(v.rsplit('/', 1)[1]) for v in datasets):
            raise ValueError('A frozen authored runtime input differs')
        methods = '\n\n'.join(map(getsource, (native.digest, native.mounted, native.checked, blind)))
        query_blob = base64.b85encode(zlib.compress(query_raw, 9))
        call = f'blind(inputs,out,{pins!r},{query_blob!r},{snippets!r},{env!r})'
        mounts, name, files = [v80.V80], SLUG, (SEAL, BLIND_ROWS)
    else:
        if not prediction_pin or len(prediction_pin) != 64 or set(prediction_pin) - set('0123456789abcdef'):
            raise ValueError('Supply the exact detached prediction seal digest')
        constants.update({k: getattr(labels, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
        read = functions(HERE / 'deep_c34_pareto.py', ('mounted', 'checked'))
        methods = '\n\n'.join((identity, read, getsource(labels.label_data), getsource(score)))
        call = f'score(inputs,out,{prediction_pin!r},{pins!r},{labels.frozen_control()!r})'
        datasets, mounts, name, files = [wheel], [BLIND_REF, labels.LABEL_REF], SLUG + '-score', (GRADE, GRADE_ROWS)
    runtime = '\n\n'.join((
        'import base64,json,os,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        getsource(write_json), methods, call,
    )) + '\n'
    compile(runtime, name, 'exec')
    meta = dict(id=f'{OWNER}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=datasets,
                kernel_sources=mounts, competition_sources=[], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), outputs=files, pins=pins, mounts=mounts, datasets=datasets)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--donor', type=Path)
    cli.add_argument('--query', type=Path)
    cli.add_argument('--prediction-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
