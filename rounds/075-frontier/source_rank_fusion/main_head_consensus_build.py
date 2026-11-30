"""Package an offline CPU replay and its separately sealed score on Kaggle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from npx_head_protection_build import SIZES
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data' / 'references'


def build(cohort, phase, out, input_sha, version):
    if len(input_sha) != 64 or any(c not in '0123456789abcdef' for c in input_sha):
        raise ValueError('Invalid input SHA-256')
    helper = run_path(str(HERE.parent / 'virtual_np' / 'build.py'))
    owner, label_sha, label_path, _ = CFG[cohort]
    source = {name: (HERE / name).read_bytes() for name in (
        'main_head_consensus.py', 'npx_head_protection.py',
    )}
    source['c39_request_cache.py'] = (HERE.parent / 'virtual_np' / 'c39_request_cache.py').read_bytes()
    lane = functions(HERE.parent / 'final_native_top5_production' / 'route.source', ['load_native_lane'])
    source['native.py'] = ('import json\nfrom hashlib import sha256\n' + lane).encode()
    apex = functions(HERE / 'vt_apex_route_transfer.py', ['no_change', 'actual_apex'])
    source['apex_recovery.py'] = (
        'import json\nfrom npx_head_protection import rankings\n'
        "LATER = (('aprior', 'submission_pre_aprior.csv'), ('uniq', 'submission_pre_uniq.csv'),"
        " ('npx', 'submission_pre_npx.csv'), ('e180x', 'submission_pre_e180x.csv'))\n"
        + apex
    ).encode()
    base_slug = f'enveda-075-{cohort}-main-head-consensus'
    if phase == 'predict':
        slug = base_slug
        parent = f'enveda-075-0511-{cohort}-native-top5'
        pins = {}
        if cohort in {'np60', 'mb110'}:
            receipt = REFERENCES / f'075-{cohort}-real-stage-replay-2026-11-28.json'
            blind = json.loads(receipt.read_bytes())['result']['blind']
            if blind['gpu_sha256'] != input_sha:
                raise ValueError('Unexpected same-run archive')
            files = ('e004_candidate_inputs.json', 'four_source_lists.json')
            pins = {name: blind['source_files'][name] for name in files}
        call = f'predict(out, {cohort!r}, {parent!r}, {SIZES[cohort]}, {input_sha!r}, {pins!r})'
    else:
        slug, parent = base_slug + '-score', base_slug
        labels = label_path.read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError('Anonymized label file differs')
        source['labels.parquet'] = labels
        call = f"score(out, {parent!r}, {input_sha!r}, tmp / 'labels.parquet', {label_sha!r})"
    for name, raw in source.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    packed = {name: helper['pack'](raw) for name, raw in source.items()}
    entry = f"""import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{helper['METRIC_BOOTSTRAP']}
out = Path('/kaggle/working')
with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    for name, (encoded, pin) in {packed!r}.items():
        raw = zlib.decompress(base64.b64decode(encoded))
        if sha256(raw).hexdigest() != pin:
            raise ValueError(name)
        (tmp / name).write_bytes(raw)
    sys.path.insert(0, directory)
    from main_head_consensus import {phase}
    {call}
"""
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{slug}', title=slug, language='python', code_file='run.py',
                    kernel_type='script', enable_gpu=False, enable_internet=False, is_private=True,
                    dataset_sources=[helper['WHEEL']], competition_sources=[],
                    kernel_sources=[f'{owner}/{parent}/{version}'], docker_image=helper['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=SIZES, required=True)
    parser.add_argument('--phase', choices=('predict', 'score'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--input-sha', required=True)
    parser.add_argument('--version', type=int, default=1)
    build(**vars(parser.parse_args()))
