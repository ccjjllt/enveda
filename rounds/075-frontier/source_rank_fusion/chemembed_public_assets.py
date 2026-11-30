"""Seal ChemEmbed's public positive-mode release on a label-free Kaggle CPU."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


OWNER = 'zhuating'
SLUG = 'enveda-075-chemembed-public-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RELEASE = 'https://github.com/faizanurv/ChemEmbed/releases/tag/v1.0.1'
DOWNLOAD = 'https://github.com/faizanurv/ChemEmbed/releases/download/v1.0.1'
ZENODO = 'https://zenodo.org/records/14778519'
COMMIT = '85dd49e9aee0c4fdd28c7befb2b31bf1f200c9ee'
SOURCE = f'https://codeload.github.com/faizanurv/ChemEmbed/tar.gz/{COMMIT}'
SEAL = 'chemembed_public_assets_seal.json'
WEIGHTS = 'model_positive.bin'
REFERENCE = 'chemembed_reference_mol2vec_300d_520k.parquet'
ARCHIVE = 'chemembed-source.tar.gz'
ASSETS = {
    WEIGHTS: (f'{DOWNLOAD}/{WEIGHTS}', 1129559599, 'b376f329f1b3759e598c9e1fd2e6b252d9f63ed2316baaff3b57be387b0b8c73'),
    REFERENCE: (f'{DOWNLOAD}/{REFERENCE}', 542472177, '41a88ef1c84e3f0bec2babfb6cac8941ae4fc37168622a94676a3e9c6c753df0'),
    ARCHIVE: (SOURCE, 49475, 'a04fc8d0a30dd79e50844154f75ae01961282200ff4b5b3c536749c1b3118a2e'),
}
SOURCE_FILES = {
    'LICENSE': (1077, '1e566110b5666ee96716964a58dda73b30808aa1125ac24ae07a0cde14f7c0b2'),
    'cnn_train/up_cnn_model.py': (2791, 'ec9ee9a851e08b17e164743bc2f6ddbae7bc9a549d7c0a00ad17cff22e68d566'),
    'data_processing.py': (16736, '60058445cab51edfba02ba9a659fb7994575e4a6f0eb5ccf834ce8bd24910f94'),
    'config.yaml': (1266, 'f35fa9b15b2b510fe3322da4547e67ac71d3a9dc5de8f1990f4a0ef1c327041a'),
}
LAYERS = {
    'conv1': (64, 1, 3),
    'conv2': (128, 64, 3),
    'conv3': (128, 128, 3),
    'conv4': (128, 128, 3),
    'conv5': (128, 128, 3),
    'conv6': (128, 128, 3),
    'fc1': (2000, 139904),
    'fc2': (1024, 2000),
    'fc3': (300, 1024),
}


def download(path, url, expected_bytes, expected_sha256):
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-chemembed-assets/1'})
    digest = sha256()
    count = 0
    with urlopen(request, timeout=90) as response, path.open('xb') as output:
        content_length = response.headers.get('Content-Length')
        if content_length is not None and int(content_length) != expected_bytes:
            raise ValueError(f'Unexpected Content-Length for {path.name}')
        while chunk := response.read(1 << 20):
            count += len(chunk)
            if count > expected_bytes:
                raise ValueError(f'Download exceeds publisher file length: {path.name}')
            digest.update(chunk)
            output.write(chunk)
    if count != expected_bytes or digest.hexdigest() != expected_sha256:
        raise ValueError(f'Download bytes differ from the frozen public asset: {path.name}')
    return dict(bytes=count, sha256=digest.hexdigest(), source=url)


def stage_source(archive_path, output):
    source_records = {}
    with tarfile.open(archive_path, 'r:gz') as archive:
        for name, (size, digest) in SOURCE_FILES.items():
            member = archive.getmember(f'ChemEmbed-{COMMIT}/{name}')
            if not member.isfile() or member.size != size:
                raise ValueError(f'Firmly pinned author source member changed: {name}')
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f'Missing author source member: {name}')
            with handle:
                data = handle.read(size + 1)
            if len(data) != size or sha256(data).hexdigest() != digest:
                raise ValueError(f'Unverified author source member: {name}')
            if name.endswith('.py'):
                ast.parse(data, filename=name)
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            source_records[name] = dict(bytes=size, sha256=digest)
    return source_records


def validate_checkpoint(path):
    from collections.abc import Mapping
    from zipfile import is_zipfile

    import torch

    if not is_zipfile(path):
        raise ValueError('Expected the PyTorch ZIP state dictionary for safe mmap inspection')
    state = torch.load(path, map_location='meta', mmap=True, weights_only=True)
    expected = {}
    for layer, dims in LAYERS.items():
        expected[f'{layer}.weight'] = dims
        expected[f'{layer}.bias'] = (dims[0],)
    if not isinstance(state, Mapping) or set(state) != set(expected):
        raise ValueError('Checkpoint parameter keys differ from the pinned author CNN')
    total = 0
    for name, dims in expected.items():
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != dims or tensor.dtype != torch.float32:
            raise ValueError(f'Unexpected checkpoint tensor metadata: {name}')
        total += tensor.numel()
    return dict(format='pytorch_zip_state_dict', tensors=len(expected), parameters=total,
                layers=LAYERS, dtype='float32', weights_only=True, meta_device=True, torch=str(torch.__version__))


def validate_reference(path):
    import math

    import pyarrow as pa
    import pyarrow.parquet as pq

    archive = pq.ParquetFile(path)
    schema = archive.schema_arrow.remove_metadata()
    embedding = 'up_molvec'
    fields = {'smile', 'inchikey', 'Precursormz', 'Molecular_Formula', embedding}
    if archive.metadata.num_rows != 520083 or not fields <= set(schema.names):
        raise ValueError('Reference row count or columns differ from the published Mol2Vec index')
    dtype = schema.field(embedding).type
    listed = pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype)
    if not listed or not pa.types.is_floating(dtype.value_type):
        raise ValueError('The published Mol2Vec field must hold floating-point vectors')
    batch = next(archive.iter_batches(batch_size=32, columns=[embedding]))
    present = [row for row in batch.column(0).to_pylist() if row is not None]
    if not present or any(len(row) != 300 or any(value is None or not math.isfinite(value) for value in row) for row in present):
        raise ValueError('The sampled Mol2Vec vectors must have 300 finite values each')
    return dict(rows=archive.metadata.num_rows, row_groups=archive.metadata.num_row_groups,
                fields={field.name: str(field.type) for field in schema}, embedding_field=embedding,
                embedding_dimensions=300, embedding_sample_rows=len(present))


def stage(output):
    from datetime import datetime, timezone
    from time import monotonic

    start = monotonic()
    with TemporaryDirectory(prefix='chemembed-public-', dir=output) as temp:
        work = Path(temp)
        sources = work / 'chemembed_author_source'
        files = {name: download(work / name, *pin) for name, pin in ASSETS.items()}
        authors = stage_source(work / ARCHIVE, sources)
        weight_summary = validate_checkpoint(work / WEIGHTS)
        reference_summary = validate_reference(work / REFERENCE)
        result = dict(status='sealed', public_assets_only=True, competition_submission=False,
                      research_inputs=False, inference=False, adduct='[M+H]+', release=RELEASE,
                      commit=COMMIT, zenodo=ZENODO, source_license='MIT',
                      reference_license='CC-BY-4.0 via the author-declared Zenodo table conversion',
                      weights_license='Publisher release verified; separately scoped binary license unconfirmed',
                      intended_use='private independent R&D evaluation', files=files,
                      author_source_files=authors, weights=weight_summary, reference=reference_summary,
                      checked_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=round(monotonic() - start, 3))
        for item in (work / WEIGHTS, work / REFERENCE, sources):
            destination = output / item.name
            if destination.exists():
                raise FileExistsError(destination)
            item.rename(destination)
        receipt = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        (work / SEAL).write_text(receipt)
        (work / SEAL).rename(output / SEAL)
        print(f'{SEAL} sha256 {sha256(receipt.encode()).hexdigest()}', flush=True)


def build(out):
    constant_names = ('RELEASE', 'ZENODO', 'COMMIT', 'SEAL', 'WEIGHTS', 'REFERENCE', 'ARCHIVE', 'ASSETS', 'SOURCE_FILES', 'LAYERS')
    runtime = '\n\n'.join((
        'import ast, json, tarfile\nfrom hashlib import sha256\nfrom pathlib import Path\n'
        'from tempfile import TemporaryDirectory\nfrom urllib.request import Request, urlopen',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constant_names),
        *(getsource(fn) for fn in (download, stage_source, validate_checkpoint, validate_reference, stage)),
        'stage(Path("/kaggle/working"))\n',
    ))
    compile(runtime, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
                kernel_sources=[], docker_image=IMAGE)
    metadata = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=meta['id']+'/1', package=str(out), runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest(), seal=SEAL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
