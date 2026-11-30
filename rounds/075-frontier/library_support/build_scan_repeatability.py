"""Build the private CPU predictor or independent grader for library repeatability."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-library-scan-repeatability'
PREDICT_INPUTS = ['jiyujia/enveda-075-np-cross-source-library/1', 'jiyujia/enveda-075-riken-cross-source-library/1']


def build(stage, out, parent=None, pin=None):
    common = run_path(str(HERE.parent / 'virtual_np' / 'build.py'))
    folder = HERE.parent / 'source_rank_fusion'
    functions = run_path(str(folder / 'real_trace_build.py'))['functions']
    source = (HERE / 'run.py').read_text().split('def rank(', 1)[0]
    source = source.replace('def collect(train, grouped):', 'def collect(train, grouped, exclude_reference):')
    start = source.index('            if (source in UNKNOWN or')
    end = source.index('                continue', start)
    source = source[:start] + '            if exclude_reference(source,device):\n' + source[end:]
    replica = (HERE / 'replicate.py').read_text().split('def replication_main():', 1)[0]
    replay = (HERE / 'scan_repeatability.py').read_text()
    shared = functions(folder / 'npx_head_protection.py', ['summary'])
    runtime = 'from pathlib import Path\nimport sys,subprocess\ninputs=Path("/kaggle/input")\n'
    if stage == 'grade':
        if not parent or not parent.startswith(f'jiyujia/{SLUG}/') or len(pin or '') != 64:
            raise ValueError('Require the exact prediction version and seal')
        parents, suffix = [parent], '-score'
        entry = f'grade({parent!r}, {pin!r})'
    else:
        parents, suffix = PREDICT_INPUTS, ''
        entry = 'predict()'
    runtime = '\n\n'.join((runtime, common['METRIC_BOOTSTRAP'], source, replica, replay, shared, entry))
    slug = SLUG + suffix
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], dataset_sources=[common['WHEEL']],
                kernel_sources=parents, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(runtime.encode()).hexdigest()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('stage', choices=('predict', 'grade'))
    args.add_argument('--out', type=Path, required=True)
    args.add_argument('--parent')
    args.add_argument('--pin')
    print(build(**vars(args.parse_args())))
