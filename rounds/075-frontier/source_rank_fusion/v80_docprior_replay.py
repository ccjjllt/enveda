"""Build an offline paired DocPrior replay from an exact source-held v80 archive."""

import argparse
import ast
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

from production import BASE_SHA


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-docprior-replay'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
REPORT = 'v80_docprior_replay_seal.json'
PICKS = 'v80_docprior_replay_blind.json'
CONTROL = (0.12, 0.12, 0.78)
PUBLIC_FACTOR = (0.05, 0.025, 0.87)


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def scoped(inputs, ref, filename):
    _, slug, _ = ref.split('/')
    path, = {p.resolve() for p in inputs.rglob(Path(filename).name)
             if slug in p.parts and p.as_posix().endswith('/' + filename)}
    return path


def frame(path):
    import pandas as pd

    value = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (list(value.columns) != ['molecule_id', 'smiles'] or value.molecule_id.duplicated().any()
            or not value.smiles.str.split(';').map(lambda rows: 1 <= len(rows) <= 25 and all(rows)).all()):
        raise ValueError(f'Invalid source archive slate: {path.name}')
    return value


def run(inputs, out, spec, stages):
    from collections import Counter
    import numpy as np
    import pandas as pd

    archive = spec['archive']
    blind_seal = scoped(inputs, archive, 'pc_guard_blind_seal.json')
    gpu_seal = scoped(inputs, archive, 'pc_guard_gpu_archive.json')
    blind = json.loads(blind_seal.read_bytes())
    original = json.loads(gpu_seal.read_bytes())
    if (digest(blind_seal) != spec['archive_seal_sha256'] or digest(gpu_seal) != blind['gpu_archive_sha256']
            or blind['query_sha256'] != spec['test_sha256'] or original['source_sha256'] != spec['public_source_sha256']
            or original['cases'] != spec['cases'] or original['status'] != 'sealed'):
        raise ValueError('Expected the exact original source-held v80 archive seal')
    merged = scoped(inputs, archive, 'submission_before_mass_lead.csv')
    v2_path = scoped(inputs, archive, 'variants/submission_V2.csv')
    custom_path = scoped(inputs, archive, 'variants/submission_CUSTOM.csv')
    features = scoped(inputs, archive, 'neural_candidate_features.parquet')
    mass_report = json.loads(scoped(inputs, archive, 'v8_report.json').read_bytes())['mass']
    prior = scoped(inputs, spec['popularity'], 'pool_popularity.csv')
    report_path = scoped(inputs, archive, 'merge_report.json')
    stock = json.loads(report_path.read_bytes())
    scope_field = stock['input_sha256']
    test_path = scoped(inputs, spec['bridge'], 'test.parquet')
    if (stock['status'] != 'applied'
            or stock['output_sha256'] != digest(merged) or digest(v2_path) != scope_field['v2']
            or digest(custom_path) != scope_field['custom'] or digest(test_path) != spec['test_sha256']):
        raise ValueError('Stage 6, variant inputs, or original acquisition evidence differs from the verified archive')
    if spec['lotus'] is not None:
        scoped(inputs, spec['lotus'], 'candidates_lotus.parquet')
    v2, custom, old = (frame(path) for path in (v2_path, custom_path, merged))
    ids = list(v2.molecule_id)
    test_ids = set(pd.read_parquet(test_path, columns=['molecule_id']).molecule_id.astype(str))
    moved = set(stock['moved_ids'])
    if (ids != list(custom.molecule_id) or ids != list(old.molecule_id) or set(ids) != test_ids
            or len(ids) != spec['cases'] or len(moved) != stock['leader_moves'] or not moved <= set(ids)):
        raise ValueError('Stage 6 slates or recorded leader moves do not describe the exact same frozen queries')

    # pxm_merge reads only physical[0]. The applied archive proves whether that head differed from V2.
    physical = v2.copy()
    head = old.smiles.str.split(';').str[0]
    for i, mid in enumerate(ids):
        if mid in moved:
            original_head = v2.smiles.iat[i].split(';')[0]
            if head.iat[i] == original_head or head.iat[i] not in v2.smiles.iat[i].split(';'):
                raise ValueError('Recorded physical head is inconsistent with the original physical candidate list')
            physical.loc[i, 'smiles'] = head.iat[i]

    with TemporaryDirectory(prefix='docprior-v80-replay-') as scratch:
        work = Path(scratch)
        (work / 'variants').mkdir()
        links = {'variants/submission_V2.csv': v2_path, 'variants/submission_CUSTOM.csv': custom_path,
                 'neural_candidate_features.parquet': features}
        for name in ('outsider_neural_features.parquet', 'effective_query_spectra.parquet'):
            peer = features.with_name(name)
            if peer.is_file():
                links[name] = peer
        for name, target in links.items():
            (work / name).symlink_to(target)
        namespace = dict(ROOT=work, COMP=test_path.parent, INPUT=inputs, pd=pd, np=np,
                         PIPELINE_DONE=True, IS_RERUN=True, SAMPLE_IDS=ids,
                         PARALLAX_DIAGNOSTICS={'control_sha256': scope_field['v2']})
        exec(stages['config'], namespace)
        if (namespace['SPEC_W'], namespace['NP_W'], namespace['LIB_HIT_GATE']) != CONTROL:
            raise ValueError('The original DocPrior weights changed')
        exec(stages['identity'], namespace)
        exec(stages['mass'], namespace)
        if namespace['MASS_REPORT'] != mass_report:
            raise ValueError('The original precursor mass prior did not reproduce')
        exec(stages['merge'], namespace)
        output = work / 'submission.csv'
        physical.to_csv(output, index=False)
        fitted = namespace['_pxm_main']()
        if fitted['status'] != 'applied' or digest(output) != stock['output_sha256'] or not frame(output).equals(old):
            raise ValueError('The original stage did not reproduce byte for byte')
        namespace.update(zip(('SPEC_W', 'NP_W', 'LIB_HIT_GATE'), PUBLIC_FACTOR, strict=True))
        physical.to_csv(output, index=False)
        alternative = namespace['_pxm_main']()
        if alternative['status'] != 'applied':
            raise ValueError('The alternate weights failed to produce an applied stage replay')
        proposed = frame(output)
        lib = namespace['LIB_MAX']

    if list(proposed.molecule_id) != ids:
        raise ValueError('The alternate stage changed frozen query coverage')
    counts = Counter()
    results = {}
    for mid, before, after in zip(ids, old.smiles, proposed.smiles, strict=True):
        base, trial = before.split(';'), after.split(';')
        if base[0] != trial[0]:
            raise ValueError('The alternate weights changed a protected first place')
        reason = 'unchanged'
        if base != trial:
            if set(base) != set(trial):
                reason = 'membership_abstention'
            elif float(lib.get(mid, 0.0)) >= .825:
                reason = 'strong_library_abstention'
            else:
                reason = 'paired_reorder'
        counts[reason] += 1
        results[mid] = dict(stock=base, public_factor=base if reason == 'membership_abstention' else trial,
                            protected_factor=trial if reason == 'paired_reorder' else base, disposition=reason)
    blind = out / PICKS
    blind.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False) + '\n')
    receipt = dict(status='sealed', competition_submission=False, truth_mounted=False, input=spec,
                   cases=len(ids), reproduced_rows=len(ids), stock_output_sha256=stock['output_sha256'],
                   merge_report_sha256=digest(report_path), popularity_sha256=digest(prior),
                   docprior_parameter_order=['SPEC_W','NP_W','LIB_HIT_GATE'],
                   stock_weights=CONTROL, public_factor_weights=PUBLIC_FACTOR, counts=dict(counts),
                   blind_sha256=digest(blind))
    (out / REPORT).write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False), flush=True)


def source_parts(source):
    if digest(source) != BASE_SHA:
        raise ValueError('Expected the exact public Koushik v80 /1 source')
    cells = [''.join(cell['source']) for cell in json.loads(source.read_bytes())['cells']]
    identity = next(node for node in ast.parse(cells[5]).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'identity_map')
    prefix, separator, _ = cells[12].partition('\ntry:\n    if not PIPELINE_DONE')
    if not separator or 'def _pxm_main():' not in prefix or 'MASS_PPM' not in cells[11]:
        raise ValueError('The public stage boundaries changed')
    stages = dict(config=cells[0], identity=ast.get_source_segment(cells[5], identity), mass=cells[11], merge=prefix)
    for name, stage in stages.items():
        compile(stage, f'{SLUG}/{name}', 'exec')
    return stages


def build(out, source, archive, archive_seal_sha256, bridge, test_sha256, cases, popularity, lotus=None):
    ref = r'[a-z0-9_]+/[a-z0-9_-]+/[1-9][0-9]*'
    datasets = [popularity] + ([lotus] if lotus else [])
    if (any(not re.fullmatch(ref, link) for link in (archive, bridge, *datasets))
            or any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in (archive_seal_sha256, test_sha256)) or cases < 1):
        raise ValueError('Expected exact archive, bridge, and public prior versions with a matching acquisition pin')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    spec = dict(archive=archive, archive_seal_sha256=archive_seal_sha256, bridge=bridge, test_sha256=test_sha256, cases=cases,
                popularity=popularity, lotus=lotus, public_source_sha256=BASE_SHA)
    stages = source_parts(source)
    imports = ('from hashlib import file_digest\nimport json, subprocess, sys\nfrom pathlib import Path\n'
               'from tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    variables = dict(REPORT=REPORT, PICKS=PICKS, CONTROL=CONTROL, PUBLIC_FACTOR=PUBLIC_FACTOR)
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key} = {value!r}' for key, value in variables.items()),
                           *(getsource(fn) for fn in (digest, scoped, frame, run)), f'run(inputs, out, {spec!r}, {stages!r})'))
    compile(runtime, SLUG, 'exec')
    owner = archive.split('/')[0]
    slug = f'{SLUG}-{cases}'
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=list(dict.fromkeys((archive, bridge))),
                dataset_sources=datasets + [common['WHEEL'] + '/1'], docker_image=IMAGE)
    content = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(content)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(content.encode()).hexdigest(), input=spec, outputs=[REPORT, PICKS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--archive', required=True)
    cli.add_argument('--archive-seal-sha256', required=True)
    cli.add_argument('--bridge', required=True)
    cli.add_argument('--test-sha256', required=True)
    cli.add_argument('--cases', type=int, required=True)
    cli.add_argument('--popularity', required=True)
    cli.add_argument('--lotus')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
