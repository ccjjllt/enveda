"""Seal one public MassSpecGym ANN-SoLo model and its Mol2vec asset on Kaggle CPU."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path


OWNER = 'zhuating'
SLUG = 'enveda-075-annsolo-mol2vec-public-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RECORD = 'https://zenodo.org/records/19560607'
COMMIT = '16685e89732e2afd8321c3eb5f38eb6abd32cbd7'
PAPER = 'https://doi.org/10.1021/jasms.5c00428'
SEAL = 'annsolo_mol2vec_public_assets_seal.json'
WEIGHTS = 'annsolo_1000_msg_train_state.pt'
MOL2VEC = 'mol2vec_author_300dim.pkl'
ANN_ZIP = 'ANN-SoLo.zip'
MOL_ZIP = 'Mol2Vec_model.zip'
MODEL_ZIP = 'TrainedModels.zip'
MODEL_ZIP_BYTES = 7977399494
MODEL_ZIP_PUBLISHER_MD5 = 'bfe631e7e457613e57c06c0ce55c770b'
MODEL_MEMBER = 'TrainedModels/MassSpecGymOriginalFolds/ANN-SoLo_1000'
MODEL_HEADER_START = 1072918026
MODEL_PACKED = 16578816
MODEL_BYTES = 17825540
MODEL_CRC = 0x53c87e29
MOL_MEMBER = 'Mol2Vec_model/model_300dim.pkl'
MOL_BYTES = 76786055
MOL_CRC = 0xba7b7e69
UPSTREAM_URL = ('https://files.pythonhosted.org/packages/ea/28/2d67fe7623146fc875a08b8758369eff65ef9a58cd0d6851bd7abaf5aac5/'
                'ann_solo-0.3.3.tar.gz')
UPSTREAM_BYTES = 397462
UPSTREAM_SHA = 'a446c7e4b4cbb8d451bd86eb934bc1d898aaf3a909e11734fb00777ee1d98c36'
SPECTRUM_SHA = 'd6395f4744951129490f7f725b75fa60fb1327235f3ff2522490cbb4cfc6e98b'
ARCHIVES = {
    ANN_ZIP: (8406727, '8b737646619240a8553da571fb2c4130'),
    MOL_ZIP: (56751042, 'f5827de24964e29bfef8438bd281b357'),
}
SOURCE = {
    'ANN-SoLo/process_file.py': ('process_file.py', 'fba323a1db7bdedf46570b7bec5b033864b3bf00a3450b57e2f2a1d2bbec6375'),
    'ANN-SoLo/config.ini': ('config.ini', '93cbbc5271ffef6b9d5d7f999c325dc0f4b0c38bf4504ceadcf48ec3fa2d1234'),
    'ANN-SoLo/dockerfile': ('dockerfile', '3ca390a33bffecb7fdcee2ae9cbe1c58249f6858a876889c954dfdf62b5c3ebe'),
}
SHAPES = {'fc1.weight': (2048, 1000), 'fc1.bias': (2048,), 'fc2.weight': (1024, 2048),
          'fc2.bias': (1024,), 'fc3.weight': (300, 1024), 'fc3.bias': (300,)}


def get_file(name, interval=None):
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'enveda-annsolo-public-assets/1'}
    if interval is not None:
        headers['Range'] = f'bytes={interval[0]}-{interval[1]}'
    request = Request(f'{RECORD}/files/{name}', headers=headers)
    return urlopen(request, timeout=60)


def download_archive(path, expected_bytes, expected_md5):
    seen, content_md5, content_sha = 0, md5(usedforsecurity=False), sha256()
    with get_file(path.name) as response, path.open('xb') as output:
        while chunk := response.read(1 << 20):
            seen += len(chunk)
            if seen > expected_bytes:
                raise ValueError(f'Archive exceeds publisher size: {path.name}')
            content_md5.update(chunk)
            content_sha.update(chunk)
            output.write(chunk)
    if (seen, content_md5.hexdigest()) != (expected_bytes, expected_md5):
        raise ValueError(f'Archive size or published MD5 mismatch: {path.name}')
    return dict(bytes=seen, publisher_md5=expected_md5, sha256=content_sha.hexdigest())


def model_range(start, end):
    with get_file(MODEL_ZIP, (start, end)) as response:
        expected_range = f'bytes {start}-{end}/{MODEL_ZIP_BYTES}'
        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
            raise ValueError('Expected exactly one bounded range from the pinned model archive')
        size = end - start + 1
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError('Truncated model archive member range')
    return data


def extract_checkpoint(path):
    start = MODEL_HEADER_START
    fields = struct.unpack('<4s5H3I2H', model_range(start, start + 29))
    signature, _, flags, codec, _, _, crc, packed, plain, name_length, extra_length = fields
    if (signature, flags, codec, crc, packed, plain, name_length) != (
            b'PK\x03\x04', 0, 8, MODEL_CRC, MODEL_PACKED, MODEL_BYTES, len(MODEL_MEMBER.encode())):
        raise ValueError('Exact ZIP local header does not reproduce central-directory pins')
    prefix = name_length + extra_length
    raw = model_range(start + 30, start + 29 + prefix + MODEL_PACKED)
    if raw[:name_length].decode() != MODEL_MEMBER:
        raise ValueError('Unexpected model archive member name')
    decoder = zlib.decompressobj(-15)
    state = decoder.decompress(raw[prefix:], MODEL_BYTES + 1)
    if (len(state) != MODEL_BYTES or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
            or zlib.crc32(state) != MODEL_CRC):
        raise ValueError('Exact model member size or CRC did not reproduce')
    with path.open('xb') as output:
        output.write(state)
    return dict(member=MODEL_MEMBER, bytes=MODEL_BYTES, compressed_bytes=MODEL_PACKED,
                header_offset=start, member_crc32=f'{MODEL_CRC:08x}', sha256=sha256(state).hexdigest(),
                full_zip_downloaded=False, publisher_full_zip_md5=MODEL_ZIP_PUBLISHER_MD5)


def verify_checkpoint(path):
    import torch

    state = torch.load(path, weights_only=True, map_location='cpu')
    if not isinstance(state, dict) or state.keys() != SHAPES.keys():
        raise ValueError('Expected exactly the six published ANN tensors')
    for name, expected_shape in SHAPES.items():
        tensor = state[name]
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_shape
                or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item()):
            raise ValueError(f'Unexpected shape or non-finite ANN tensor: {name}')
    return dict(tensors=SHAPES, input_dimensions=SHAPES['fc1.weight'][1], output_dimensions=300,
                parameters=sum(value.numel() for value in state.values()), weights_only=True,
                torch=str(torch.__version__))


def extract_mol2vec(archive_path, target):
    digest, seen = sha256(), 0
    with ZipFile(archive_path) as archive:
        member = archive.getinfo(MOL_MEMBER)
        if (member.file_size, member.CRC) != (MOL_BYTES, MOL_CRC):
            raise ValueError('Mol2vec archive member metadata changed')
        with archive.open(member) as source, target.open('xb') as output:
            while chunk := source.read(1 << 20):
                seen += len(chunk)
                if seen > MOL_BYTES:
                    raise ValueError('Mol2vec member exceeded pinned size')
                digest.update(chunk)
                output.write(chunk)
    if seen != MOL_BYTES:
        raise ValueError('Incomplete Mol2vec member')

    opcode_count, global_names, protocol = 0, set(), 0
    with target.open('rb') as serialized:
        for opcode, argument, _ in pickletools.genops(serialized):
            opcode_count += 1
            if opcode.name == 'PROTO':
                protocol = argument
            if opcode.name == 'GLOBAL':
                global_names.add(argument)
        if serialized.read(1):
            raise ValueError('Unexpected data after Mol2vec pickle stop opcode')
    if not opcode_count:
        raise ValueError('No Mol2vec pickle opcodes found')
    return dict(member=MOL_MEMBER, bytes=seen, member_crc32=f'{MOL_CRC:08x}', sha256=digest.hexdigest(),
                pickle_protocol=protocol, pickle_opcodes=opcode_count, pickle_globals=sorted(global_names),
                pickle_deserialized=False,
                training_source='Author-declared original Mol2vec, unsupervised ZINC15 and ChEMBL23 structures')


def extract_source(archive_path, output):
    output.mkdir()
    source_pins = {}
    with ZipFile(archive_path) as archive:
        for member, (name, expected_sha) in SOURCE.items():
            entry = archive.getinfo(member)
            if entry.file_size > 40000:
                raise ValueError(f'Unexpected size of public source: {member}')
            raw = archive.read(entry)
            if sha256(raw).hexdigest() != expected_sha:
                raise ValueError(f'Published source pin changed: {member}')
            (output / name).write_bytes(raw)
            source_pins[name] = dict(bytes=len(raw), sha256=expected_sha)
        member = archive.getinfo('ANN-SoLo/ANN-SoLo/LICENSE.txt')
        if (member.file_size, member.CRC) != (11357, 2069693628):
            raise ValueError('ANN-SoLo license file metadata changed')
        license_text = archive.read(member)
        if not (b'Apache License' in license_text and b'Version 2.0' in license_text):
            raise ValueError('Unrecognized upstream license')
        (output / 'LICENSE.txt').write_bytes(license_text)
        source_pins['LICENSE.txt'] = dict(bytes=len(license_text), sha256=sha256(license_text).hexdigest())
    return source_pins


def verify_upstream(out):
    request = Request(UPSTREAM_URL, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-annsolo-public-assets/1'})
    with urlopen(request, timeout=60) as response:
        raw = response.read(UPSTREAM_BYTES + 1)
    if (len(raw), sha256(raw).hexdigest()) != (UPSTREAM_BYTES, UPSTREAM_SHA):
        raise ValueError('ANN-SoLo v0.3.3 PyPI source checksum changed')
    with tarfile.open(fileobj=BytesIO(raw), mode='r:gz') as tar:
        source, = (member for member in tar.getmembers() if member.name.endswith('/ann_solo/spectrum.py'))
        if not source.isfile() or source.size > 40000:
            raise ValueError('Unexpected published spectrum transformation member')
        spectrum = tar.extractfile(source).read()
    if sha256(spectrum).hexdigest() != SPECTRUM_SHA:
        raise ValueError('The PyPI ANN-SoLo transform no longer agrees with the version tag')
    vector, = (node for node in ast.parse(spectrum).body
               if isinstance(node, ast.FunctionDef) and node.name == 'spectrum_to_vector')
    arguments = {arg.arg for arg in vector.args.args}
    if 'hash_len' not in arguments or 'include_nl' in arguments:
        raise ValueError('The author inference transform must remain the single-projection release')
    (out / 'ann_solo-0.3.3.tar.gz').write_bytes(raw)
    (out / 'spectrum.py').write_bytes(spectrum)
    return dict(version='0.3.3', source_url=UPSTREAM_URL, source_bytes=UPSTREAM_BYTES, source_sha256=UPSTREAM_SHA,
                spectrum_sha256=SPECTRUM_SHA, feature_input_dimensions=1000, neutral_loss_projection=False)


def stage(out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='annsolo-public-', dir=out) as scratch:
        work = Path(scratch)
        archives = {name: download_archive(work / name, *pins) for name, pins in ARCHIVES.items()}
        checkpoint = extract_checkpoint(work / WEIGHTS)
        verified = verify_checkpoint(work / WEIGHTS)
        mol2vec = extract_mol2vec(work / MOL_ZIP, work / MOL2VEC)
        author_sources = extract_source(work / ANN_ZIP, work / 'annsolo_author_source')
        upstream = verify_upstream(work / 'annsolo_author_source')
        result = dict(status='sealed', public_assets_only=True, research_inputs=False,
                      competition_submission=False, inference=False, record=RECORD, paper=PAPER,
                      benchmark_source_commit=COMMIT, asset_license='CC-BY-4.0',
                      annsolo_upstream_license='Apache-2.0',
                      spectrum_training_source='MassSpecGym original train fold, CASMI2022 InChIKey-14 omitted',
                      feature_lineage='Fixed ANN-SoLo hashing, no calibrated NIST binning or frequencies',
                      feature_interface='The published Dockerfile installs the PyPI package, not the bundled development tree.',
                      feature_config=dict(min_mz=30, max_mz=2000, bin_size=.01, round_decimals=1, rank_scaling=True,
                                          min_relative_intensity=.0001, max_peaks=1000, remove_precursor=False),
                      archives=archives, checkpoint=checkpoint, checkpoint_validation=verified,
                      mol2vec=mol2vec, author_source=author_sources, upstream=upstream)
        for name in (WEIGHTS, MOL2VEC, 'annsolo_author_source'):
            (work / name).rename(out / name)
        raw = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        (work / SEAL).write_text(raw)
        (work / SEAL).rename(out / SEAL)
        print(f'{SEAL} sha256 {sha256(raw.encode()).hexdigest()}', flush=True)


def build(out, owner=OWNER):
    names = ('RECORD', 'PAPER', 'COMMIT', 'SEAL', 'WEIGHTS', 'MOL2VEC', 'ANN_ZIP', 'MOL_ZIP', 'MODEL_ZIP',
             'MODEL_ZIP_BYTES', 'MODEL_ZIP_PUBLISHER_MD5', 'MODEL_MEMBER', 'MODEL_HEADER_START', 'MODEL_PACKED',
             'MODEL_BYTES', 'MODEL_CRC', 'MOL_MEMBER', 'MOL_BYTES', 'MOL_CRC', 'UPSTREAM_URL', 'UPSTREAM_BYTES',
             'UPSTREAM_SHA', 'SPECTRUM_SHA', 'ARCHIVES', 'SOURCE', 'SHAPES')
    runtime = '\n\n'.join((
        'import ast, json, pickletools, struct, tarfile, zlib\nfrom hashlib import md5, sha256\nfrom io import BytesIO\nfrom pathlib import Path\n'
        'from tempfile import TemporaryDirectory\nfrom urllib.request import Request, urlopen\nfrom zipfile import ZipFile',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in names),
        *(getsource(fn) for fn in (get_file, download_archive, model_range, extract_checkpoint, verify_checkpoint,
                                    extract_mol2vec, extract_source, verify_upstream, stage)),
        'stage(Path("/kaggle/working"))\n',
    ))
    compile(runtime, 'run.py', 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[],
                    competition_sources=[], kernel_sources=[], docker_image=IMAGE)
    raw_metadata = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw_metadata)
    return dict(ref=metadata['id'] + '/1', package=str(out), seal=SEAL,
                runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw_metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=(OWNER, 'jiyujia'), default=OWNER)
    print(json.dumps(build(**vars(parser.parse_args()))))
