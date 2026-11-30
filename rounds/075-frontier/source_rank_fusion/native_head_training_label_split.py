"""Export disjoint fit and validation labels from the sealed native head roster."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-labels'
ROSTER = 'native_head_training_labels.json'
MANIFEST = 'native_head_training_labels_seal.json'
COUNTS = {'fit': 256, 'internal': 128, 'external': 128}


def export(inputs, out, role, ref, pin, expected_image):
    slug = ref.split('/')[1]
    source, = {path.resolve() for path in inputs.rglob(MANIFEST) if slug in path.parts}
    raw = source.read_bytes()
    manifest = json.loads(raw)
    if (sha256(raw).hexdigest() != pin or manifest['status'] != 'sealed'
            or manifest['mode'] != 'labels' or manifest['labels_exported'] is not True
            or manifest['competition_submission'] is not False or manifest['new_model_requests'] != 0
            or manifest['cases'] != 512 or set(manifest['outputs']) != {ROSTER}):
        raise ValueError('Original private label roster is not the exact sealed version')
    labels = source.with_name(ROSTER).read_bytes()
    if manifest['outputs'][ROSTER] != {'bytes': len(labels), 'sha256': sha256(labels).hexdigest()}:
        raise ValueError('Original label bytes differ')
    source_rows = json.loads(labels)
    if len(source_rows) != 512:
        raise ValueError('Unexpected original label population')
    ids = [row['molecule_id'] for row in source_rows]
    delimited = lambda values: ('\n'.join(values) + '\n').encode()
    if len(set(ids)) != 512 or sha256(delimited(ids)).hexdigest() != manifest['roster_sha256']:
        raise ValueError('Original IDs differ from the frozen roster')
    counts = {split: sum(row['split'] == split for row in source_rows) for split in COUNTS}
    if counts != COUNTS or len({row['scaffold_component'] for row in source_rows}) != len(ids):
        raise ValueError('The frozen holdout split or scaffold-component exclusions differ')
    held = [row for row in source_rows if (row['split'] == 'fit') == (role == 'fit')]
    result = json.dumps(held, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    file = f'native_head_{role}_labels.json'
    out.mkdir(parents=True, exist_ok=True)
    (out / file).write_bytes(result)
    report = dict(status='sealed', scope=role, cases=len(held), original_cases=len(source_rows),
                  counts={split: sum(r['split'] == split for r in held) for split in COUNTS},
                  source=ref, source_seal_sha256=pin, source_roster_sha256=manifest['roster_sha256'],
                  query_ids_sha256=sha256(delimited([row['molecule_id'] for row in held])).hexdigest(),
                  outputs={file: {'bytes': len(result), 'sha256': sha256(result).hexdigest()}},
                  image=expected_image, new_model_requests=0, competition_submission=False)
    (out / 'native_head_partition_seal.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def build(out, role):
    receipt = json.loads((REFS / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    label, blind = (receipt['verified'][mode] for mode in ('labels', 'blind'))
    if (receipt['status'] != 'VERIFIED' or label['seal']['cases'] != 512
            or label['seal']['roster_sha256'] != blind['seal']['roster_sha256']):
        raise ValueError('Both exact train roster assets must already be verified')
    image = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'
    slug = f'{SLUG}-{role}'
    header = 'import json\nfrom hashlib import sha256\nfrom pathlib import Path'
    constants = '\n'.join(f'{name} = {globals()[name]!r}' for name in ('ROSTER', 'MANIFEST', 'COUNTS'))
    runtime = '\n\n'.join((header, constants, getsource(export),
                          f'export(Path("/kaggle/input"), Path("/kaggle/working"), {role!r}, '
                          f'{label["ref"]!r}, {label["seal_sha256"]!r}, {image!r})')) + '\n'
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[label['ref']], dataset_sources=[], docker_image=image)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], mode=role, runtime_sha256=sha256(runtime.encode()).hexdigest(), mount=label['ref'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('fit', 'validation'))
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(build(args.out, args.role)))
