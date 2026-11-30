"""Build private, offline CPU notebooks for NPX replay and separate scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SIZES = {'mb110': 110, 'np60': 60, 'class1': 48}


def build(cohort, phase, out, input_sha, version=1):
    if len(input_sha) != 64 or any(c not in '0123456789abcdef' for c in input_sha):
        raise ValueError('Invalid input SHA256')
    h = run_path(str(HERE.parent / 'virtual_np/build.py'))
    owner, label_sha, label_path, _ = CFG[cohort]
    protocol = (REFERENCES / '075-npx-head-protection-protocol-2026-11-28.json').read_bytes()
    protocol_sha = sha256(protocol).hexdigest()
    source = {'npx_head_protection.py': (HERE / 'npx_head_protection.py').read_bytes(),
              'npx_head_protection_protocol.json': protocol,
              'c39_request_cache.py': (HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes()}
    native = functions(HERE.parent / 'final_native_top5_production/route.source', ['load_native_lane'])
    source['native.py'] = ('import json\nfrom hashlib import sha256\n' + native).encode()
    base_slug = 'enveda-075-' + cohort + '-npx-head-protection'
    gpu_slug = 'enveda-075-0511-' + cohort + '-native-top5'
    if phase == 'predict':
        slug = base_slug
        parent = gpu_slug
        pins = {}
        if cohort == 'mb110':
            archive = json.loads((REFERENCES / '075-mb110-real-stage-replay-2026-11-28.json').read_bytes())
            blind = archive['result']['blind']
            if input_sha != blind['gpu_sha256']:
                raise ValueError('MB110 seal differs from independent real-stage run')
            pins = {name: pin for name, pin in blind['source_files'].items() if name in {
                'submission_pre_npx.csv', 'submission_pre_e180x.csv', 'pc_lists.json',
                'e004_candidate_inputs.json', 'final_top5_c41_provenance.json'}}
        call = f"predict(out, {cohort!r}, {parent!r}, {SIZES[cohort]}, {input_sha!r}, {protocol_sha!r}, {pins!r})"
    else:
        slug = base_slug + '-score'
        parent = base_slug
        labels = label_path.read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError('Incorrect held-out label file')
        source['labels.parquet'] = labels
        call = f"score(out, {parent!r}, {input_sha!r}, tmp / 'labels.parquet', {label_sha!r}, {protocol_sha!r})"

    bundle = {name: h['pack'](data) for name, data in source.items()}
    entry = f"""import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{h['METRIC_BOOTSTRAP']}
out = Path('/kaggle/working')
with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    for name, (compressed, pin) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(compressed))
        if sha256(raw).hexdigest() != pin:
            raise ValueError(name)
        (tmp / name).write_bytes(raw)
    sys.path.insert(0, directory)
    from npx_head_protection import {phase}
    {call}
"""
    for name, data in source.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(entry)
    meta = dict(id=owner + '/' + slug, title=slug, language='python', code_file='run.py',
                kernel_type='script', enable_gpu=False, enable_internet=False, is_private=True,
                dataset_sources=[h['WHEEL']], competition_sources=[],
                kernel_sources=[f'{owner}/{parent}/{version}'], docker_image=h['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=SIZES, required=True)
    parser.add_argument('--phase', choices=('predict', 'score'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--input-sha', required=True)
    parser.add_argument('--version', type=int, default=1)
    build(**vars(parser.parse_args()))
