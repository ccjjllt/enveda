"""Mirror the exact qualified E180121 acquisition bytes using its readable anonymous upstream."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import e180121_v80_source_held_archive as original
from pluskal_v80_acquisition_archive import write_package
from production_v80_c32_ce_guard import CUSTODY, pin_mounts


VERIFIED = original.REFERENCES / '075-e180121-v80-acquisition-bridge-v2-2026-11-30.json'
BRIDGE_PIN = '3384743acdfa8b09420a352003c5cf691d02a21b6d6ce21e1581ea114455dd92'
SAMPLE_PIN = 'b61210f75d16bf0b18547bb1aea2de58c2cd76122cec68b442860ea57a0d08cf'
BLIND_MANIFEST = 'e180_blind_input.json'
OWNERS = ('zhuating', 'qingyu1232')


def qualified_bridge():
    receipt = json.loads(VERIFIED.read_bytes())
    result = receipt['result']
    expected_files = {'test.parquet': original.QUERY_SHA, 'sample_submission.csv': SAMPLE_PIN}
    raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    if (receipt['ref'] != f'{original.OWNER}/{original.BRIDGE}/2'
            or receipt['status'] != 'VERIFIED_BRIDGE' or receipt['kaggle_status'] != 'COMPLETE'
            or receipt['aggregate_sha256'] != BRIDGE_PIN or sha256(raw).hexdigest() != BRIDGE_PIN
            or result['status'] != 'BRIDGED' or result['train_identity_excluded'] or result['e18096_identity_excluded']
            or (result['cases'], result['scans'], result['scan_eV']) != (original.CASES, original.SCANS, original.ENERGIES)
            or result['output_sha256'] != expected_files or result['labels_exported'] or result['competition_submission']):
        raise ValueError('Only the original complete 121-case anonymous bridge can be mirrored')
    return receipt, raw


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mirror(inputs, out, source_ref, source_pin, raw, seal_pin):
    slug = source_ref.split('/')[1]
    manifest, = (path for path in inputs.rglob(BLIND_MANIFEST) if slug in path.parts)
    if digest(manifest) != source_pin or sha256(raw).hexdigest() != seal_pin:
        raise ValueError('Unexpected anonymous upstream manifest or verified bridge seal')
    upstream, qualified = json.loads(manifest.read_bytes()), json.loads(raw)
    files = qualified['output_sha256']
    if ((upstream['molecules'], upstream['spectra'], upstream['sha256']['train.parquet'])
            != (qualified['cases'], qualified['scans'], qualified['train_sha256'])
            or any(upstream['sha256'][name] != pin for name, pin in files.items())):
        raise ValueError('The readable anonymous roster differs from the qualified original')
    with TemporaryDirectory(dir=out) as work:
        stage = Path(work)
        for name, pin in files.items():
            staged = stage / name
            shutil.copyfile(manifest.with_name(name), staged)
            if digest(staged) != pin:
                raise ValueError(f'Unexpected anonymous acquisition bytes in {name}')
        for name in files:
            (stage / name).replace(out / name)
        (stage / SEAL).write_bytes(raw)
        (stage / SEAL).replace(out / SEAL)
    print(json.dumps(dict(status='mirrored_exact', source_ref=source_ref, source_sha256=source_pin,
                          bridge_sha256=seal_pin, cases=qualified['cases'], scans=qualified['scans'],
                          output_sha256=files, labels_exported=False, competition_submission=False)), flush=True)


def build_mirror(out, owner):
    receipt, raw = qualified_bridge()
    common = run_path(str(original.HERE.parent / 'virtual_np/build.py'))
    source = '\n\n'.join((
        'from hashlib import file_digest, sha256\nimport json, shutil\nfrom pathlib import Path\n'
        'from tempfile import TemporaryDirectory',
        f'BLIND_MANIFEST = {BLIND_MANIFEST!r}\nSEAL = {original.SEAL!r}',
        getsource(digest), getsource(mirror),
        f'mirror(Path("/kaggle/input"), Path("/kaggle/working"), {original.BLIND_REF!r},\n'
        f'       {original.BLIND_SEAL!r}, {raw!r}, {BRIDGE_PIN!r})',
    )) + '\n'
    compile(source, original.BRIDGE, 'exec')
    meta = dict(id=f'{owner}/{original.BRIDGE}', title=original.BRIDGE, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=[], kernel_sources=[original.BLIND_REF],
                docker_image=common['IMAGE'])
    return write_package(out, meta, source.encode(), dict(device='CPU', labels_exported=False,
                         source_ref=original.BLIND_REF, source_sha256=original.BLIND_SEAL,
                         verified_bridge_ref=receipt['ref'], bridge_sha256=BRIDGE_PIN,
                         outputs=[original.SEAL, *sorted(receipt['result']['output_sha256'])]))


def build_archive(out, owner, source, mirror_receipt):
    verified, raw = qualified_bridge()
    evidence = json.loads(mirror_receipt.read_bytes())
    same_owner_ref = f'{owner}/{original.BRIDGE}/1'
    if (evidence['ref'] != same_owner_ref or evidence['status'] != 'VERIFIED_BRIDGE'
            or evidence['kaggle_status'] != 'COMPLETE' or evidence['aggregate_sha256'] != BRIDGE_PIN
            or evidence['result'] != verified['result'] or evidence['competition_submission']):
        raise ValueError('Expected a completed same-owner exact mirror with the original sealed aggregate')
    with TemporaryDirectory(prefix='e180121-exact-mirror-archive-') as work:
        root = Path(work)
        seal = root / original.SEAL
        seal.write_bytes(raw)
        native = root / 'native'
        package = original.build_archive(native, source, seal, BRIDGE_PIN, verified['ref'])
        content = (native / 'experiment.ipynb').read_bytes()
        meta = json.loads((native / 'kernel-metadata.json').read_bytes())
        if meta['kernel_sources'].count(verified['ref']) != 1:
            raise ValueError('Expected one private acquisition mount in the verified archive builder')
        meta['kernel_sources'].remove(verified['ref'])
        pin_mounts(meta, json.loads(CUSTODY.read_bytes())['catalog_observation'])
        meta['kernel_sources'].append(same_owner_ref)
        meta['id'] = f'{owner}/{original.ARCHIVE}'
        details = {name: package[name] for name in ('device', 'labels_mounted', 'bridge_sha256', 'query_sha256',
                   'cases', 'scans', 'policy', 'source_sha256', 'source_metadata_sha256', 'outputs')}
        details.update(bridge_ref=same_owner_ref, verified_bridge_ref=verified['ref'], unchanged_native_code=True)
        return write_package(out, meta, content, details)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for stage in ('bridge', 'archive'):
        parser = stages.add_parser(stage)
        parser.add_argument('--owner', choices=OWNERS, default=OWNERS[0])
        parser.add_argument('--out', type=Path, required=True)
        if stage == 'archive':
            parser.add_argument('--source', type=Path, required=True)
            parser.add_argument('--mirror-receipt', type=Path, required=True)
    args = vars(cli.parse_args())
    stage = args.pop('stage')
    print(json.dumps((build_mirror if stage == 'bridge' else build_archive)(**args), allow_nan=False))
