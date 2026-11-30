"""Package an offline static audit of the published DualLGD CANOPUS checkpoint."""

from argparse import ArgumentParser
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from checkpoint_metadata import KEYS, LINEAGE_MARKERS, inspect


RELEASE_REF = 'jiyujia/enveda-075-duallgd-zenodo-20281201/1'
RELEASE_SEAL = 'duallgd_release_seal.json'
CHECKPOINT = 'duallgd_canopus.ckpt'
OUTPUT = 'duallgd_checkpoint_audit.json'
SLUG = 'enveda-075-duallgd-canopus-checkpoint-audit'


def audit(inputs, out, expected_release_seal):
    release_slug = RELEASE_REF.split('/')[1]
    release_dirs = {path.parent.resolve() for path in inputs.rglob(RELEASE_SEAL)
                    if release_slug in path.parts and path.is_file()}
    if len(release_dirs) != 1:
        raise ValueError('Expected one seal from the pinned DualLGD release notebook')
    release_dir, = release_dirs
    release_file = release_dir / RELEASE_SEAL
    raw = release_file.read_bytes()
    release_pin = sha256(raw).hexdigest()
    if release_pin != expected_release_seal:
        raise ValueError('The mounted DualLGD release seal differs from the pinned seal')

    release = json.loads(raw)
    if (release['status'] != 'PINNED' or release['source'] != SOURCE or release['bytes'] != SIZE
            or release['archive_md5'] != PUBLISHED_MD5 or release['checkpoint_execution'] is not False
            or release['doi'] != '10.5281/zenodo.20281201' or release['license'] != 'CC-BY-4.0'
            or not re.fullmatch(r'[0-9a-f]{64}', release['archive_sha256'])):
        raise ValueError('The seal does not describe the verified public DualLGD archive')

    member = release['retained'].get(CHECKPOINT)
    if (member is None or Path(member['path']).name != CHECKPOINT or not 0 < member['bytes'] <= SIZE
            or not re.fullmatch(r'[0-9a-f]{64}', member['sha256'])
            or release['members'].count({'path': member['path'], 'bytes': member['bytes']}) != 1):
        raise ValueError('The verified archive does not identify one retained CANOPUS checkpoint')
    checkpoint = release_dir / CHECKPOINT
    if checkpoint.stat().st_size != member['bytes']:
        raise ValueError('The mounted CANOPUS checkpoint size differs from the verified archive member')
    digest = sha256()
    with checkpoint.open('rb') as stream:
        while block := stream.read(BLOCK):
            digest.update(block)
    checkpoint_pin = digest.hexdigest()
    if checkpoint_pin != member['sha256']:
        raise ValueError('The mounted CANOPUS checkpoint differs from the verified archive member')

    metadata = inspect(checkpoint)
    if metadata['deserialized'] is not False:
        raise ValueError('Expected only static inspection of the checkpoint')
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode('utf-8')
    record = dict(status='STATIC_AUDITED', release_ref=RELEASE_REF, release_seal_sha256=release_pin,
                  archive_md5=release['archive_md5'], archive_sha256=release['archive_sha256'],
                  release_doi=release['doi'], release_license=release['license'],
                  checkpoint=CHECKPOINT, checkpoint_sha256=checkpoint_pin, checkpoint_bytes=member['bytes'],
                  lineage_verified=False, deserialized=False, metadata=metadata,
                  metadata_sha256=sha256(metadata_bytes).hexdigest())
    (out / OUTPUT).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


def build(out, release_seal_sha256):
    if not re.fullmatch(r'[0-9a-f]{64}', release_seal_sha256):
        raise ValueError('Provide the SHA-256 of the exact completed release seal')
    release_script = Path(__file__).resolve().parents[1] / 'source_rank_fusion/duallgd_release_fetch.py'
    protocol = run_path(str(release_script))
    constants = {key: protocol[key] for key in ('SOURCE', 'SIZE', 'PUBLISHED_MD5', 'BLOCK')}
    constants.update(RELEASE_REF=RELEASE_REF, RELEASE_SEAL=RELEASE_SEAL, CHECKPOINT=CHECKPOINT,
                     OUTPUT=OUTPUT, KEYS=tuple(sorted(KEYS)), LINEAGE_MARKERS=LINEAGE_MARKERS)
    runtime = '\n\n'.join((
        'from hashlib import sha256\nimport json\nfrom pathlib import Path\n'
        'from pickletools import genops\nimport re\nfrom zipfile import ZipFile',
        '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
        getsource(inspect),
        getsource(audit),
        f"audit(Path('/kaggle/input'), Path('/kaggle/working'), {release_seal_sha256!r})",
    )) + '\n'
    compile(runtime, 'run.py', 'exec')
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                    dataset_sources=[], competition_sources=[], kernel_sources=[RELEASE_REF])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime, encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return dict(runtime_sha256=sha256(runtime.encode('utf-8')).hexdigest(), mounts=[RELEASE_REF], output=OUTPUT)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--release-seal-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.release_seal_sha256)))
