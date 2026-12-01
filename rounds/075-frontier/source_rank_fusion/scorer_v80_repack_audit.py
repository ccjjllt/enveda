"""Check whether a v80 scorer mirror can be replaced by attributable artifacts."""

import argparse
from hashlib import file_digest
from inspect import getsource
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package


OWNER = 'zhuating'
SLUG = 'enveda-075-scorer-v80-repack-audit'
MIRROR = 'godgod3/casmi26-scorer-train-v80-1/1'
ORIGINAL = 'popwenman/casmi26-scorer-train-v80/1'
REPORT = 'scorer_v80_repack_audit.json'
RUNTIME = (
    'kit_staged/best_validation_model.pt', 'kit_staged/final_model.pt', 'kit_staged/config.json',
    'kit_staged/model.py', 'kit_staged/features.py', 'kit_staged/inference.py', 'kit_staged/molecules.parquet',
    'casmi_spectrum_model_ours_v80/best_validation_model.pt',
    'casmi_spectrum_model_ours_v80/final_model.pt', 'casmi_spectrum_model_ours_v80/config_used.json',
    'casmi_spectrum_model_ours_v80/model.py', 'casmi_spectrum_model_ours_v80/features.py',
)


def inventory(inputs, ref):
    slug = ref.split('/')[1]
    candidates = {p.resolve() for p in inputs.rglob(slug) if p.is_dir()}
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one mounted artifact for {ref}')
    root, = candidates
    files = {p.relative_to(root).as_posix(): p for p in root.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    sizes = {name: path.stat().st_size for name, path in files.items()}
    if not 0 < len(files) <= 100 or sum(sizes.values()) > 400_000_000:
        raise ValueError('Unexpected scorer artifact inventory size')
    result = {}
    for name, path in sorted(files.items()):
        with path.open('rb') as stream:
            result[name] = dict(bytes=sizes[name], sha256=file_digest(stream, 'sha256').hexdigest())
    return result


def audit(inputs, output):
    mirror, original = (inventory(inputs, ref) for ref in (MIRROR, ORIGINAL))
    common = set(mirror) & set(original)
    equal = sorted(name for name in common if mirror[name] == original[name])
    changed = sorted(common - set(equal))
    result = dict(status='audited', comparison='Raw byte hashes only. No weights, pickles or code executed.',
                  mirror_ref=MIRROR, original_ref=ORIGINAL, mirror=mirror, original=original,
                  byte_equal=equal, changed=changed, mirror_only=sorted(set(mirror) - common),
                  original_only=sorted(set(original) - common), runtime_paths=list(RUNTIME),
                  runtime_byte_equal=all(name in equal for name in RUNTIME),
                  model_execution=False, competition_input_read=False, competition_submission=False)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    (output / REPORT).write_text(payload)
    print(json.dumps(dict(equal=len(equal), changed=len(changed),
                          runtime_byte_equal=result['runtime_byte_equal'])), flush=True)


def build(out):
    source = '\n'.join(('from hashlib import file_digest', 'import json', 'from pathlib import Path',
                        *(f'{key}={globals()[key]!r}' for key in ('MIRROR', 'ORIGINAL', 'REPORT', 'RUNTIME')),
                        getsource(inventory), getsource(audit),
                        'audit(Path("/kaggle/input"), Path("/kaggle/working"))')) + '\n'
    compile(source, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[ORIGINAL],
                dataset_sources=[MIRROR], competition_sources=[])
    return write_package(out, meta, source.encode(), dict(outputs=[REPORT], device='CPU', timeout_seconds=600))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out), allow_nan=False))
