"""Stage the revised FRIGID base release for an offline Kaggle experiment."""

import argparse
from hashlib import md5, sha256
from http.client import IncompleteRead
from inspect import getsource
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


SLUG = 'enveda-075-frigid-revised-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
FRIGID_COMMIT = '5adba44b643e444b5b28e54645ce8dde11df2437'
MIST_COMMIT = '48e339be6535546c87ba4f6b81a0f787c2e4ac40'
TOKENIZER_REVISION = '3d5fa0988383e898d5ac5db7cd52bf715bc37061'
ARCHIVE_NAME = 'frigid_pretrained_checkpoints.tar.gz'
ARCHIVE_BYTES = 2614091122
ARCHIVE_MD5 = '5a663a3000664ded0cc62fc5a4ca39e0'
DECODER_MEMBER = 'frigid_pretrained_checkpoints/DLM.ckpt'
HISTORICAL_DLM_SHA = 'b6177c2d43448380aba80ff41c01461ea34ca2ca93b213986954c5afb7f0f457'
FRIGID_RECORD = 23543494
MIST_RECORD = 23303289
SEAL = 'frigid_revised_assets.json'
CHUNK = 4 << 20
CHECKPOINTS = {
    'mist_canopus_aug.ckpt': (289222801, '9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195'),
    'mist_canopus_noaug.ckpt': (289222983, 'ff1f6897ca3b77eeed5ee17efc46ede61f80db0579bf028fffb85b86cb07752c'),
    'mist_msg_aug.ckpt': (289222437, '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'),
    'mist_msg_noaug.ckpt': (289222619, '6f8df582df36aa4a984f120efee14ee0a62f3a7723caa770b856a6e704236727'),
}
TOKENIZER_FILES = {
    'tokenizer.json': (46319, '0db5f4dbdc7e8ff759e98483759611a426e187ee7f3f0a91edc8800abe7bf140'),
    'config.json': (951, 'ec272072a97e037b05d67d66b596e93f364be9b1e649e45f00696dd1fcd40e32'),
    'generation_config.json': (132, 'cc3602c46545ac0fabefd92f9da414eddc8d6ba0784cb8d01918a72a6692bc30'),
}


class ArchiveStream:
    def __init__(self, source):
        self.source = source
        self.size = 0
        self.md5 = md5()
        self.sha256 = sha256()

    def read(self, count):
        data = self.source.read(count)
        self.size += len(data)
        if self.size > ARCHIVE_BYTES:
            raise ValueError('FRIGID response exceeds the pinned compressed size')
        self.md5.update(data)
        self.sha256.update(data)
        return data


def with_retries(action):
    for attempt in range(4):
        try:
            return action()
        except (URLError, IncompleteRead, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
            sleep(5 * (attempt + 1))


def release_file(record, name):
    return f'https://zenodo.org/api/records/{record}/files/{name}/content'


def open_url(url):
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-frigid-release-audit/1'})
    return urlopen(request, timeout=90)


def copy_bounded(source, target, limit):
    size, checksum = 0, sha256()
    with target.open('wb') as output:
        for chunk in iter(lambda: source.read(CHUNK), b''):
            size += len(chunk)
            if size > limit:
                raise ValueError(f'{target.name} exceeds the expected size bound')
            checksum.update(chunk)
            output.write(chunk)
    return dict(bytes=size, sha256=checksum.hexdigest())


def download(url, target, limit, expected=None):
    def attempt():
        with open_url(url) as response:
            result = copy_bounded(response, target, limit)
        if expected and (result['bytes'], result['sha256']) != (limit, expected):
            raise ValueError(f'{target.name} differs from its pinned artifact bytes')
        return dict(result, source=url)

    return with_retries(attempt)


def extract_decoder(target):
    url = release_file(FRIGID_RECORD, ARCHIVE_NAME)

    def attempt():
        decoder = None
        with open_url(url) as response:
            wire = ArchiveStream(response)
            with tarfile.open(fileobj=wire, mode='r|gz', bufsize=CHUNK) as archive:
                for item in archive:
                    if item.name.removeprefix('./') != DECODER_MEMBER:
                        continue
                    if decoder is not None or not item.isfile() or not 0 < item.size <= 3_000_000_000:
                        raise ValueError('Unexpected DLM member in the pinned FRIGID archive')
                    with archive.extractfile(item) as stream:
                        decoder = copy_bounded(stream, target, item.size)
                    if decoder['bytes'] != item.size:
                        raise ValueError('The FRIGID DLM member is truncated')
            while wire.read(CHUNK):
                pass
            if decoder is None or (wire.size, wire.md5.hexdigest()) != (ARCHIVE_BYTES, ARCHIVE_MD5):
                raise ValueError('The FRIGID release archive checksum or DLM member differs')
            receipt = dict(url=url, bytes=wire.size, md5=ARCHIVE_MD5, sha256=wire.sha256.hexdigest(),
                           zenodo_record=FRIGID_RECORD, license='Apache-2.0')
        return dict(decoder, member=DECODER_MEMBER, matches_historical=decoder['sha256'] == HISTORICAL_DLM_SHA), receipt

    return with_retries(attempt)


def stage(out, names):
    start = monotonic()
    with TemporaryDirectory(prefix='frigid-revised-', dir=out) as directory:
        staging = Path(directory)
        (staging / 'frigid-tokenizer').mkdir()
        source = staging / 'frigid-author-source.zip'
        source_info = download(f'https://codeload.github.com/coleygroup/FRIGID/zip/{FRIGID_COMMIT}', source, 32 << 20)
        with ZipFile(source) as archive:
            root = 'FRIGID-' + FRIGID_COMMIT
            if (archive.comment.decode() != FRIGID_COMMIT
                    or f'{root}/src/dlm/sampler.py' not in archive.namelist()
                    or f'{root}/src/mist/models/checkpoint.py' not in archive.namelist()):
                raise ValueError('FRIGID source differs from its pinned revision')
        files = {source.name: dict(source_info, git_commit=FRIGID_COMMIT)}
        tokenizer_base = f'https://huggingface.co/datamol-io/safe-gpt/resolve/{TOKENIZER_REVISION}/'
        for name, (limit, expected) in TOKENIZER_FILES.items():
            relative = 'frigid-tokenizer/' + name
            files[relative] = download(tokenizer_base + name, staging / relative, limit, expected)
        for name in names:
            limit, expected = CHECKPOINTS[name]
            files[name] = download(release_file(MIST_RECORD, name), staging / name, limit, expected)
            print(f'Verified {name}', flush=True)
        files['DLM.ckpt'], release = extract_decoder(staging / 'DLM.ckpt')
        for name in files:
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
        report = dict(status='verified', scope='author weights and code only', competition_submission=False,
                      frigid_commit=FRIGID_COMMIT, mist_commit=MIST_COMMIT, mist_record=MIST_RECORD,
                      mist_license='MIT', tokenizer_revision=TOKENIZER_REVISION, frigid_archive=release,
                      files=files, elapsed_seconds=round(monotonic() - start, 3))
        (staging / SEAL).write_text(json.dumps(report, indent=2) + '\n')
        (staging / SEAL).replace(out / SEAL)
    print(json.dumps(report), flush=True)


def build(out, owner, include_msg):
    constants = ('FRIGID_COMMIT', 'MIST_COMMIT', 'TOKENIZER_REVISION', 'ARCHIVE_NAME', 'ARCHIVE_BYTES', 'ARCHIVE_MD5',
                 'DECODER_MEMBER', 'HISTORICAL_DLM_SHA', 'FRIGID_RECORD', 'MIST_RECORD', 'SEAL', 'CHUNK',
                 'CHECKPOINTS', 'TOKENIZER_FILES')
    names = [name for name in CHECKPOINTS if include_msg or name.startswith('mist_canopus')]
    imports = ('from hashlib import md5, sha256\nfrom http.client import IncompleteRead\nimport json\n'
               'from pathlib import Path\nimport tarfile\nfrom tempfile import TemporaryDirectory\n'
               'from time import monotonic, sleep\nfrom urllib.error import URLError\n'
               'from urllib.request import Request, urlopen\nfrom zipfile import ZipFile')
    runtime = '\n\n'.join((imports, '\n'.join(f'{key} = {globals()[key]!r}' for key in constants),
                          *(getsource(item) for item in (ArchiveStream, with_retries, release_file, open_url,
                              copy_bounded, download, extract_decoder, stage)),
                          f'stage(Path("/kaggle/working"), {names!r})\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], kernel_sources=[], competition_sources=[], model_sources=[], docker_image=IMAGE)
    meta = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(meta)
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta.encode()).hexdigest(), receipt=SEAL, archive_md5=ARCHIVE_MD5,
                output=['DLM.ckpt', 'frigid-author-source.zip', *('frigid-tokenizer/' + n for n in TOKENIZER_FILES),
                        *names, SEAL], encoder_sha256={name: CHECKPOINTS[name][1] for name in names})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('jiyujia', 'ccjjllt'), default='jiyujia')
    parser.add_argument('--include-msg', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.owner, args.include_msg)))
