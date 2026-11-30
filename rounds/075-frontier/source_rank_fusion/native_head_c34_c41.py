"""Freeze exact blind C34 lists and native ICEBERG/GLACIER head features."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path

import los_e18057_fpnet_cache as cache
import production_v80_c34_depth_cpu_parity as parity
from production_v80_c34_depth import ARCHIVE_CELL, C34_CELL, V4_META_SHA, V4_SOURCE_SHA, archived_literal
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'artifacts/075-frontier/production-v80-guarded-npx-v4'
ROSTER = ROOT / 'data/references/075-native-head-training-roster-2026-11-29.json'
SLUG = 'enveda-075-native-head-c34-c41'
ROWS = 'native_head_c34_c41_rows.json'
SEAL = 'native_head_c34_c41_seal.json'
BLIND_FILE = 'native_head_training_blind_seal.json'
FOLD = cache.FOLD + '/5'
MODELS = ('ice', 'gl')
CASES, SCANS = 512, 988
C34_LIMIT, HEAD_LIMIT = 25, 5
C34_SECONDS, TOTAL_SECONDS = 4 * 3600, 8 * 3600
C34_WORKERS = 4
INNER_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'


def load_blind(inputs, pins):
    import csv
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, BLIND_FILE, pins['ref'].split('/')[1]), pins['seal_sha256'])
    blind = json.loads(path.read_bytes())
    if (blind['status'] != 'sealed' or blind['mode'] != 'blind' or blind['labels_exported'] is not False
            or blind['competition_submission'] is not False or blind['new_model_requests'] != 0
            or (blind['cases'], blind['scans']) != (CASES, SCANS)
            or any(blind[key] != pins['seal'][key] for key in ('outputs', 'roster_sha256', 'scans_sha256'))
            or set(blind['outputs']) != {'test.parquet', 'sample_submission.csv'}
            or any(inputs.rglob('native_head_training_labels.json'))
            or any(inputs.rglob('train.parquet'))):
        raise ValueError('Native C34/C41 requires the isolated 512-case anonymous measured roster')
    test = checked(path.with_name('test.parquet'), blind['outputs']['test.parquet']['sha256'])
    sample = checked(path.with_name('sample_submission.csv'), blind['outputs']['sample_submission.csv']['sha256'])
    with sample.open(newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if reader.fieldnames != ['molecule_id', 'smiles'] or any(row['smiles'] != 'CCO' for row in rows):
            raise ValueError('The roster sample contains a non-placeholder value')
    ids = [row['molecule_id'] for row in rows]
    table = pq.read_table(test)
    mids, sids = (table[name].to_pylist() for name in ('molecule_id', 'spectrum_id'))
    if (len(mids) != SCANS or len(set(sids)) != SCANS or len(ids) != CASES or ids != sorted(set(mids))
            or sha256((''.join(mid + '\n' for mid in ids)).encode()).hexdigest() != blind['roster_sha256']
            or sha256((''.join(f'{mid}/{sid}\n' for mid, sid in zip(mids, sids, strict=True))).encode()).hexdigest()
                != blind['scans_sha256']
            or set(table['adduct'].to_pylist()) != {'[M+H]+'}
            or set(table['ionization_mode'].to_pylist()) != {'positive'}):
        raise ValueError('Exact anonymous query roster, scan order or native ion route changed')
    return test, ids


def edge_signature(path):
    """Record the same first/last 4 MiB digest used for large v4 source inputs."""
    size = path.stat().st_size
    if size <= 32 * 1024**2:
        return dict(bytes=size, sha256=digest(path))
    with path.open('rb') as stream:
        first = stream.read(4 * 1024**2)
        stream.seek(-4 * 1024**2, 2)
        last = stream.read(4 * 1024**2)
    return dict(bytes=size, edge_sha256=sha256(first + last).hexdigest())


def c34(inputs, out, scratch, test, auth_sources, provenance):
    import os
    import sys
    import subprocess

    for name, source in auth_sources.items():
        (scratch / name).write_text(source)
    v3mod = mounted(inputs, 'fpnet_0.pt', ASSET.split('/')[1], 'casmi26-v3-models').parent
    v3code = v3mod / 'code'
    fold0 = checked(mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1]), CHECKPOINTS['fpnet_fold0.pt'])
    for name in ('fpnet_0.pt', 'fpnet_1.pt'):
        checked(v3mod / name, CHECKPOINTS[name])
    for name, pin in V3_HASHES.items():
        checked(v3code / 'casmi' / name, pin)
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool'), POOL_SHA).parent
    bits = checked(pool / 'fp_bits.npy', BIT_PIN)
    checked(fold0.with_name('fp_bits.npy'), BIT_PIN)
    prior = checked(mounted(inputs, 'aligned_public_priors.py', POPULARITY.split('/')[1]), PRIOR_HELPER_SHA).parent
    tier = mounted(inputs, 'pc_smiles.npy', POPULARITY.split('/')[1], 'casmi26-pubchem-tier').parent
    if tier.parent != prior:
        raise ValueError('The pinned C34 tier and aligned priors do not share their original root')
    arrays = {'pool_fp': pool / 'pool_fp.npy', 'tier_mass': tier / 'pc_mass.npy', 'tier_offset': tier / 'pc_off.npy',
              'tier_smiles': tier / 'pc_smiles.npy', 'delta_mass': prior / 'delta_pc_mass.npy',
              'growth_mass': prior / 'growth_pc_mass.npy'}
    provenance['database_runtime'] = {name: edge_signature(path) for name, path in arrays.items()}
    env = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold0), PYTHONHASHSEED='0',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_CACHE_DIR=str(scratch / 'numba_cache'), **POP_ENV)
    result = out / 'native_head_c34_original.json'
    args = [str(v3code), str(v3mod), str(pool), str(tier), str(test), str(result), str(C34_WORKERS)]
    subprocess.run([sys.executable, str(scratch / 'pc_runner.py'), *args], env=env,
                   cwd=scratch, check=True, timeout=C34_SECONDS)
    return result, json.loads(result.read_bytes())


def recover_candidates(original, ids, ice_fuse):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if not original.keys() <= set(ids):
        raise ValueError('C34 runner returned non-roster queries')
    rows, candidates = {}, {}
    for mid in ids:
        entry = original.get(mid)
        if entry is None:
            rows[mid] = dict(status='no_c34_row', candidates=[], native_literals=[], c34=[], c41=[])
            continue
        literal, keys, ranked = (entry[key] for key in ('pc', 'pc_keys', 'pc_fz'))
        evidence = entry['promotion_evidence']
        n = len(literal)
        if (not len(set(literal)) == len(keys) == len(set(keys)) == len(ranked) == n <= C34_LIMIT
                or set(keys) != set(evidence)
                or not isfinite(entry['target']) or entry['target'] <= 0):
            raise ValueError(f'Invalid exact C34 candidate fields at {mid}')
        details = []
        for index, (smiles, key, prior_score) in enumerate(zip(literal, keys, ranked, strict=True), 1):
            item = evidence[key]
            molecule = Chem.MolFromSmiles(smiles)
            if (molecule is None or item['smiles'] != smiles or prior_score != item['S']
                    or any(not isfinite(value) for value in (prior_score, item['raw_fz'], item['pop']))):
                raise ValueError(f'C34 likelihood or authored score key does not match candidate {mid}/{index}')
            details.append(dict(smiles=smiles, key=key, c34_rank=index, c34_score=prior_score,
                                fpnet_raw_fz=item['raw_fz'], c34_prior=item['pop'],
                                formula=CalcMolFormula(molecule)))
        forms = [item['formula'] for item in details]
        native = list(dict.fromkeys(ice_fuse.ice_candidates(literal, forms, C34_LIMIT))) if n else []
        if not set(native) <= set(literal):
            raise ValueError(f'Author native C41 candidate selector left the C34 slate at {mid}')
        if n:
            candidates[mid] = list(dict.fromkeys([*native, *literal[:HEAD_LIMIT]]))
        rows[mid] = dict(status='candidate_list' if n else 'empty_c34', candidates=details, native_literals=native,
                         c34=literal, c41=literal.copy(), neutral_mass=entry['target'],
                         best_pool_raw_fz=(entry['best_pool_fz'] if isfinite(entry['best_pool_fz']) else None))
    return rows, candidates


def request_rows(test, candidates, ice_fuse, scratch):
    import pandas as pd

    table = pd.read_parquet(test)
    items = ice_fuse.build_ice_input(table, candidates)
    items = [row for row in items if row['spectra']]
    expected = {row['mid']: row for row in items}
    if len(expected) != len(items) or not expected.keys() <= candidates.keys():
        raise ValueError('Native C41 accepted a duplicate or unknown query')
    sample_counts = table.groupby('molecule_id').size().to_dict()
    for mid, row in expected.items():
        if (row['cands'] != candidates[mid] or not 0 < len(row['spectra']) <= sample_counts[mid]
                or any(s['adduct'] != '[M+H]+' or s['mode'] != 'positive' for s in row['spectra'])):
            raise ValueError(f'Native C41 altered candidates or left measured [M+H]+ at {mid}')
    request = scratch / 'native_head_request.json'
    wire = json.dumps(items).encode()
    request.write_bytes(wire)
    spectral_hashes = {mid: sha256(raw).hexdigest() for mid, raw in spectral_array_bytes(request).items()}
    plan = dict(request_bytes=wire, queries={mid: dict(spectra_sha256=pin) for mid, pin in spectral_hashes.items()})
    return plan, expected, spectral_hashes


def seal_ranks(rows, chosen, accepted, hashes, scores, ice_fuse, gl_fuse):
    for mid, row in rows.items():
        request = accepted.get(mid)
        literal = row['c34']
        native = set(row.pop('native_literals'))
        row['requested'] = bool(request)
        row['requested_candidates'] = len(request['cands']) if request else 0
        row['measured_scans_accepted'] = len(request['spectra']) if request else 0
        row['accepted_spectra_sha256'] = hashes.get(mid)
        wire_row = json.dumps(request).encode() if request else None
        row['accepted_request_row_sha256'] = sha256(wire_row).hexdigest() if wire_row is not None else None
        ice, gl = (scores[model].get(mid, {}) for model in MODELS)
        baseline_ice = {smiles: v for smiles, v in ice.items() if smiles in native}
        baseline_gl = {smiles: v for smiles, v in gl.items() if smiles in native}
        order = list(range(len(literal)))
        if baseline_ice:
            args = (literal, [item['key'] for item in row['candidates']],
                    [item['c34_score'] for item in row['candidates']],
                    [item['formula'] for item in row['candidates']])
            order = list(ice_fuse.rerank(*args, baseline_ice, lam=1.0, top_n=C34_LIMIT))
            if any(score is not None for score in baseline_gl.values()):
                order = list(gl_fuse.rerank_multi(*args, [baseline_ice, baseline_gl], [1.0, 1.0], top_n=C34_LIMIT))
        if sorted(order) != list(range(len(literal))):
            raise ValueError(f'Native C41 failed to preserve the original C34 slate at {mid}')
        row['c41'] = [literal[i] for i in order]
        positions = {smiles: i for i, smiles in enumerate(row['c41'], 1)}
        if not set(row['c41'][:HEAD_LIMIT]) <= set(chosen.get(mid, ())):
            raise ValueError(f'A candidate entering the C41 head lacks native request eligibility at {mid}')
        requested = set(request['cands']) if request else set()
        for item in row['candidates']:
            smiles = item['smiles']
            item.update(c41_rank=positions[smiles], c41_native_candidate=smiles in native,
                        physical_requested=smiles in requested, ice=ice.get(smiles), gl=gl.get(smiles))
    return rows


def run(inputs, out, blind, auth_sources, provenance):
    from tempfile import TemporaryDirectory

    from rdkit import rdBase
    import torch

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or not torch.cuda.is_available():
        raise ValueError('This blind predictor requires a Kaggle CUDA slot and the official metric RDKit')
    test, ids = load_blind(inputs, blind)
    with TemporaryDirectory(prefix='native-head-', dir=out) as directory:
        scratch = Path(directory)
        original_path, original = c34(inputs, out, scratch, test, auth_sources, provenance)
        # Each verified subprocess uses its own original offline simulator environment.
        packages = mounted_models(inputs)
        ice_fuse = original_helper(packages['ice'], 'ice')
        gl_fuse = original_helper(packages['gl'], 'gl')
        rows, proposed = recover_candidates(original, ids, ice_fuse)
        plan, accepted, hashes = request_rows(test, proposed, ice_fuse, scratch)
        if not accepted:
            raise ValueError('The native C41 request has no measured spectra and no learnable features')
        _claw_preseed_site(str(packages['ice']), str(scratch / 'ice_site'))
        scores, models = run_depth_models(plan, work=scratch, inputs=inputs, deadline=start + TOTAL_SECONDS,
                                          spectral_array_bytes=spectral_array_bytes)
        rows = seal_ranks(rows, proposed, accepted, hashes, scores, ice_fuse, gl_fuse)
        artifacts = {'native_head_c34_original.json': digest(original_path)}
        native = out / 'native_head_c41_native'
        native.mkdir()
        for model in MODELS:
            for filename in (f'{model}_in.json', f'{model}_out.json', f'{model}_out.json.meta.json'):
                path = scratch / 'c34_depth_forward' / f'{model}_work' / filename
                name = f'native_head_c41_native/{filename}'
                path.rename(out / name)
                artifacts[name] = digest(out / name)
        write_json(out / ROWS, rows)
        artifacts[ROWS] = digest(out / ROWS)
    outcome = dict(status='sealed', cases=len(rows), scans=SCANS, prediction_scope='Exact C34 PubChem-only '
                   'K25 with its original static main-pool exclusion, then author C41 on that branch. '
                   'Physical scoring additionally covers original top-five singletons without using their '
                   'scores in the stock within-formula C41 baseline. Main, APEX, and full v4 are outside scope.',
                   competition_submission=False, labels_exported=False, label_mounts=[],
                   c34_rows=len(original), c34_nonempty=sum(bool(r['c34']) for r in rows.values()),
                   c41_changed=sum(r['c34'] != r['c41'] for r in rows.values()),
                   original_head_literals=sum(len(r['c34'][:HEAD_LIMIT]) for r in rows.values()),
                   final_head_literals=sum(len(r['c41'][:HEAD_LIMIT]) for r in rows.values()),
                   physical_queries=len(accepted),
                   physical_candidate_spectra=sum(len(r['cands']) * len(r['spectra']) for r in accepted.values()),
                   head_finite={arm: {m: sum(c[m] is not None for r in rows.values()
                                             for c in r['candidates'] if c[f'{arm}_rank'] <= HEAD_LIMIT)
                                      for m in MODELS} for arm in ('c34', 'c41')},
                   release={'blind_ref': blind['ref'], 'blind_seal_sha256': blind['seal_sha256'],
                            'query_sha256': blind['seal']['outputs']['test.parquet']['sha256'],
                            'roster_sha256': blind['seal']['roster_sha256'], 'scans_sha256': blind['seal']['scans_sha256']},
                   native_runtime=models, source=provenance, artifacts=artifacts,
                   device=torch.cuda.get_device_name(0), seconds=round(monotonic() - start, 3))
    write_json(out / SEAL, outcome)
    print(json.dumps({k: outcome[k] for k in ('cases', 'c34_nonempty', 'c41_changed', 'physical_queries',
                                              'physical_candidate_spectra', 'head_finite', 'seconds')}), flush=True)


def build(out, base=BASE):
    import base64
    import ast
    from np60_c34_reserve_transfer import site_source
    from v80_depth_forward import MODEL_PINS

    roster = json.loads(ROSTER.read_bytes())
    blind = roster['verified']['blind']
    if (roster['status'] != 'VERIFIED' or blind['ref'] != 'jiyujia/enveda-075-native-head-training-roster-blind/1'
            or (blind['seal']['cases'], blind['seal']['scans']) != (CASES, SCANS)
            or blind['seal']['labels_exported'] is not False):
        raise ValueError('The fixed 512/988 label-free roster has not been independently verified')
    source, metadata = ((base / name).read_bytes() for name in ('experiment.ipynb', 'kernel-metadata.json'))
    if (sha256(source).hexdigest(), sha256(metadata).hexdigest()) != (V4_SOURCE_SHA, V4_META_SHA):
        raise ValueError('Expected the exact sealed v4 source and runtime')
    book = json.loads(source)
    bundle = ''.join(book['cells'][ARCHIVE_CELL]['source'])
    inner = base64.b64decode(archived_literal(bundle, 'FROZEN_B64')[1], validate=True)
    inner_pin = archived_literal(bundle, 'FROZEN_SHA256')[1]
    if sha256(inner).hexdigest() != inner_pin or inner_pin != INNER_SHA:
        raise ValueError('The author frozen inner notebook hash changed')
    cells = json.loads(inner)['cells']
    c34_cell, c41_cell = (''.join(cells[i]['source']) for i in (C34_CELL, 41))
    if sha256(c34_cell.encode()).hexdigest() != cache.CELL_PIN:
        raise ValueError('Expected the original native C34 cell')
    core, prior, runner = (archived_literal(c34_cell, k)[1] for k in ('CORE', 'V17_PATCH', 'RUNNER'))
    auth = {'pc_runner.py': runner, 'probe_core2.py': core + prior}
    datasets = [parity.ASSET, parity.POPULARITY, FOLD, parity.WHEEL]
    custody = json.loads((ROOT / 'data/references/075-v80-official-input-custody-2026-11-28.json').read_bytes())
    versions = custody['catalog_observation']['dataset_versions']
    if any(versions[ref.rsplit('/', 1)[0]]['version'] != int(ref.rsplit('/', 1)[1]) for ref in datasets):
        raise ValueError('The C34/C41 source dataset versions are inconsistent with custody')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    v3 = cache.literals((HERE.parent / 'virtual_np/score.py').read_text(), 'V3_HASHES')['V3_HASHES']
    env = parity.original_environment(''.join(cells[26]['source']))
    source_info = dict(v4_sha256=V4_SOURCE_SHA, v4_inner_sha256=inner_pin, c34_cell_sha256=cache.CELL_PIN,
                       c41_cell_sha256=sha256(c41_cell.encode()).hexdigest(), assets=datasets, pop_env=env,
                       c34_sources={name: sha256(code.encode()).hexdigest() for name, code in auth.items()},
                       checkpoints=cache.CHECKPOINTS, v3_sources=v3, c41_models=MODEL_PINS)
    support = site_source()['native_site.py']
    forward = (HERE / 'v80_depth_forward.py').read_text()
    forward = forward.replace('from v80_depth_apply import finite_score',
                              'from math import isfinite\n\n'
                              'def finite_score(value):\n'
                              '    return type(value) in (int, float) and isfinite(value)', 1)
    if 'from v80_depth_apply' in forward:
        raise ValueError('The packed native worker still requires an external local module')
    compile(forward, 'native_worker.py', 'exec')
    own = Path(__file__)
    const = {key: globals()[key] for key in (
        'ROWS', 'SEAL', 'BLIND_FILE', 'FOLD', 'MODELS', 'CASES', 'SCANS', 'C34_LIMIT',
        'HEAD_LIMIT', 'C34_SECONDS', 'TOTAL_SECONDS', 'C34_WORKERS')}
    const.update(ASSET=parity.ASSET, POPULARITY=parity.POPULARITY, POOL_SHA=parity.POOL_SHA,
                 PRIOR_HELPER_SHA=parity.PRIOR_HELPER_SHA, BIT_PIN=cache.BIT_PIN,
                 CHECKPOINTS=cache.CHECKPOINTS, V3_HASHES=v3, POP_ENV=env)
    run_code = '\n\n'.join((
        'import json, subprocess, sys\nfrom hashlib import file_digest, sha256\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic\n'
        'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{key} = {value!r}' for key, value in const.items()),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('write_json',)),
        functions(HERE.parent / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
        functions(HERE.parent / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
        support,
        functions(own, ('load_blind', 'edge_signature', 'c34', 'recover_candidates', 'request_rows', 'seal_ranks', 'run')),
        f'with TemporaryDirectory(prefix="native-head-worker-") as directory:\n'
        f'    Path(directory, "native_worker.py").write_text({forward!r})\n'
        '    sys.path.insert(0, directory)\n'
        '    from native_worker import mounted_models, run_depth_models\n'
        f'    run(inputs, out, {blind!r}, {auth!r}, {source_info!r})\n',
    ))
    compile(run_code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(run_code)
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=True, enable_internet=False, enable_tpu=False,
                dataset_sources=datasets, competition_sources=[], kernel_sources=[blind['ref']], model_sources=[],
                machine_shape='NvidiaTeslaT4', docker_image=json.loads(metadata)['docker_image'])
    meta_path = out / 'kernel-metadata.json'
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'] + '/1', kernel_sources=meta['kernel_sources'], dataset_sources=datasets,
                runtime_sha256=sha256(run_code.encode()).hexdigest(), metadata_sha256=sha256(meta_path.read_bytes()).hexdigest(),
                outputs=[SEAL, ROWS, 'native_head_c34_original.json', 'native_head_c41_native/'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--base', type=Path, default=BASE)
    print(json.dumps(build(**vars(cli.parse_args()))))
