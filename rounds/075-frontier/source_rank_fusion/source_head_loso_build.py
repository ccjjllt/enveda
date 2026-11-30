"""Package three private CPU steps for the fixed source head experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data' / 'references'
SLUG = 'enveda-075-v80-source-head-loso'
COHORTS = ('np60', 'mb110', 'e18057')
E180_LABELS = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
OWNER = 'jiyujia'


def freeze_inputs(archive):
    configs = {}
    refs = []
    for cohort in COHORTS:
        trace = json.loads((REFERENCES / f'075-{cohort}-real-stage-replay-2026-11-28.json').read_bytes())
        apex = json.loads((REFERENCES / f'075-{cohort}-vt-apex-route-2026-11-28.json').read_bytes())
        blind = trace['result']['blind']
        independent = apex['prediction_seal']
        configs[cohort] = dict(cohort=cohort, gpu_pin=blind['gpu_sha256'], pred_pin=blind['prediction_sha256'],
                               trace_ref=trace['ref'], trace_slug=trace['ref'].split('/')[1],
                               apex=independent, apex_pin=apex['prediction_seal_sha256'],
                               apex_ref=apex['prediction'], apex_slug=apex['prediction'].split('/')[1])
        if apex['prediction_status'] != 'COMPLETE' or independent['original_gpu_seal_sha256'] != blind['gpu_sha256']:
            raise ValueError(f'Different APEX and stock archive for {cohort}')
        if cohort != 'mb110':
            refs.extend((trace['ref'], apex['prediction']))
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != configs['mb110']['pred_pin']:
        raise ValueError('Frozen MB110 archive differs')
    return configs, refs, raw


def build(stage, out, archive=None, parent_version=None, seal_sha=None):
    helper = run_path(str(HERE.parent / 'virtual_np' / 'build.py'))
    source = {'source_head_loso.py': (HERE / 'source_head_loso.py').read_bytes()}
    source['npx_helpers.py'] = ('from collections import defaultdict\nfrom hashlib import sha256\n'
                               'import json\nfrom pathlib import Path\n\n' + functions(
                                   HERE / 'npx_head_protection.py', ['payload', 'mounted', 'dump', 'summary'])).encode()
    source['metric_identity.py'] = ('from collections import Counter\nfrom functools import lru_cache\n\n'
                                    + functions(HERE.parent / 'virtual_np' / 'c39_request_cache.py',
                                                ['identity_function'])).encode()
    phase_slug = f'{SLUG}-{stage}'
    datasets = []
    bootstrap = ''
    if stage == 'freeze':
        configs, refs, raw = freeze_inputs(archive)
        source['mb110_trace.json'] = raw
        call = f'freeze(out, {configs!r}, tmp / "mb110_trace.json", label_assets)'
    else:
        if not (parent_version and len(seal_sha or '') == 64 and all(x in '0123456789abcdef' for x in seal_sha)):
            raise ValueError('Require a completed predecessor seal and explicit version')
        parent = SLUG + ('-freeze' if stage == 'predict' else '-predict')
        refs = [f'{OWNER}/{parent}/{parent_version}']
        args = ', label_assets' if stage == 'grade' else ''
        call = f'{stage}(out, {parent!r}, {seal_sha!r}{args})'
    label_setup = ''
    if stage != 'predict':
        refs.append(E180_LABELS)
        datasets = [helper['WHEEL']]
        bootstrap = helper['METRIC_BOOTSTRAP']
        label_expr = []
        for cohort in COHORTS:
            _, pin, path, _ = CFG[cohort]
            if path:
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != pin:
                    raise ValueError(f'{cohort} label pack hash differs')
                name = f'{cohort}_labels.parquet'
                source[name] = raw
                location = f'tmp / {name!r}'
            else:
                location = f'mounted({E180_LABELS.split("/")[1]!r}, "labels.parquet")'
            label_expr.append(f'{cohort!r}: ({location}, {pin!r})')
        label_setup = 'label_assets = {' + ', '.join(label_expr) + '}'
    for name, raw in source.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    bundle = {name: helper['pack'](raw) for name, raw in source.items()}
    entry = f'''import base64, sys, tempfile, zlib, subprocess
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{bootstrap}
out = Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='source-head-loso-') as directory:
    tmp = Path(directory)
    for name, (compressed, digest) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(compressed))
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f'Corrupt bundled file {{name}}')
        (tmp / name).write_bytes(raw)
    sys.path.insert(0, directory)
    from npx_helpers import mounted
    from source_head_loso import {stage}
    {label_setup}
    {call}
'''
    compile(entry, phase_slug, 'exec')
    code = entry.encode()
    if len(code) >= 1_000_000:
        raise ValueError('Pack exceeds the Kaggle source size limit')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_bytes(code)
    metadata = dict(id=f'{OWNER}/{phase_slug}', title=phase_slug, kernel_type='script',
                    code_file='run.py', language='python', is_private=True,
                    enable_gpu=False, enable_internet=False, dataset_sources=datasets,
                    competition_sources=[], kernel_sources=refs, docker_image=helper['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(source_sha256=sha256(code).hexdigest(), source_bytes=len(code), sources=refs,
                model_sha256=sha256(source['source_head_loso.py']).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--archive', type=Path)
    cli.add_argument('--parent-version', type=int)
    cli.add_argument('--seal-sha')
    print(json.dumps(build(**vars(cli.parse_args())), sort_keys=True))
