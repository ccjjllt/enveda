"""Seal the authors' ICEBERG 2.1 MassSpecGym known-energy checkpoint pair on Kaggle."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import pickletools
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


SLUG = 'enveda-075-iceberg21-msg-simulation-assets'
SEAL = 'iceberg21_msg_simulation_assets.json'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
COMMIT = 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
SOURCE = f'https://codeload.github.com/coleygroup/ms-pred/zip/{COMMIT}'
README = f'https://github.com/coleygroup/ms-pred/blob/{COMMIT}/README.md#pretrained-iceberg-21-model-weights-on-massspecgym'
RELEASE = 'https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?dl=1&rlkey=rccvo52cehh75ma1yy8jji46t'
MSG_REVISION = '018a9542378725cf5620423f930608730c36dd8c'
MSG_CARD = f'https://huggingface.co/api/datasets/roman-bushuiev/MassSpecGym/revision/{MSG_REVISION}'
CONFIG = 'configs/iceberg/msg_simulation/'
SOURCE_PINS = {
    'LICENSE': '611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
    'README.md': '7c971d39e935f46125db2a6859d2f6130996794abeaab4375740bb44ce88529e',
    'pyproject.toml': '237027bbbc2fac33466bfedb7df9802938ba07bec763c93d728f2c6eaa332434',
    'src/ms_pred/iceberg/predict_smis.py': '0c04914dc4207142bc9f941ab1da4e9df9c1e38051a385f4f665f0fc7b3c45cf',
    'src/ms_pred/iceberg/joint_model.py': '49f19f841fcbd2f9b60d6e493b7815918f76819ea6a56cb542a353f8dbaa66df',
    'src/ms_pred/iceberg/gen_model.py': 'ba030eae70aad75137f70c63fc289d7b9b0f205e915eb97c76248118750a5d12',
    'src/ms_pred/iceberg/inten_model.py': '230c1c469ff175608efc92e00bef1e7f76e9cd1e712bf1223841e35188e2cf4c',
    f'{CONFIG}dag_train_msg_simulation.yaml': '08f14fff9f1def418d986f4090df77da2f7b3b07c192face95e91aef24792ed5',
    f'{CONFIG}dag_inten_train_msg_simulation.yaml': '49dfcb273d77106b6d8457c05ee126b2f3536638c88380e4bc5d415317892ab0',
    f'{CONFIG}dag_inten_contr_finetune_msg_simulation.yaml': 'f445bdf71d55522ce2b5d086ba8b7dee638690dbfec147eb071909932f1e6c0c',
    'run_scripts/iceberg/msg_simulation/run_all.sh': 'da5fe80aa935a2490be1da62b4469a6ad5ff01104f95c31856f552354b7387b7',
    'run_scripts/iceberg/msg_simulation/03_train_dag_inten_msg_simulation.sh': '5342e92f31892bd54ecfb274583e7086ec615d6dc756fe107bc2a77e0b80a351',
}
CHECKPOINTS = {'gen/best.ckpt': 'iceberg21_msg_simulation_gen.ckpt',
               'inten_contr/best.ckpt': 'iceberg21_msg_simulation_inten_contr.ckpt'}
KNOWN_GENERATOR_PREFIX = '36d05242d3e2831012e6e15fb5e7421582f66829e657ca95757cd67310a4870f'


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def fetch(url, destination, maximum):
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'Enveda public model research'})
            with urlopen(request, timeout=60) as response, destination.open('wb') as output:
                size = 0
                while chunk := response.read(1 << 20):
                    size += len(chunk)
                    if size > maximum:
                        raise ValueError(f'{destination.name} exceeded its expected size')
                    output.write(chunk)
                if not size:
                    raise ValueError(f'Empty asset: {destination.name}')
            return
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def checkpoint_info(path, member):
    with ZipFile(path) as checkpoint:
        members = checkpoint.namelist()
        pkl, = (item for item in checkpoint.infolist() if item.filename.endswith('/data.pkl'))
        if pkl.file_size > 2_000_000 or not any('/data/' in name for name in members):
            raise ValueError(f'Unexpected checkpoint ZIP layout: {member}')
        metadata = checkpoint.read(pkl)

    strings = {argument for _, argument, _ in pickletools.genops(metadata) if isinstance(argument, str)}
    lineage = sorted(string for string in strings if 'msg_simulation' in string.lower())
    unexpected = sorted(string for string in strings if re.search(r'(?:nist[^ ]{0,8}/|/nist\d+)', string, re.I))
    if not lineage or unexpected:
        raise ValueError(f'Unexpected checkpoint dataset lineage: {member}, {lineage}, {unexpected}')
    declared = {key: value for key, value in {
        'adducts': sorted({'[M+H]+', '[M+Na]+'} & strings),
        'instruments': sorted({'Orbitrap', 'QTOF', 'timsTOF'} & strings),
        'support_fields': sorted({'supported_adducts', 'supported_instruments', 'support_metadata_source'} & strings),
    }.items() if value}
    return dict(member=member, bytes=path.stat().st_size, sha256=digest(path), archive_entries=len(members),
                pickle_sha256=sha256(metadata).hexdigest(), metadata_lineage=lineage, static_support_tokens=declared)


def stage(out):
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        repo = temp / 'ms_pred_iceberg21_source.zip'
        fetch(SOURCE, repo, 120_000_000)
        with ZipFile(repo) as code:
            source_root = f'ms-pred-{COMMIT}'
            for name, expected in SOURCE_PINS.items():
                raw = code.read(f'{source_root}/{name}')
                if sha256(raw).hexdigest() != expected:
                    raise ValueError(f'Unexpected author source: {name}')
                if name.endswith('.py'):
                    compile(raw, name, 'exec')

        download = temp / 'msg_simulation.zip'
        fetch(RELEASE, download, 90_000_000)
        terms = {}
        artifacts = {}
        with ZipFile(download) as archive:
            names = archive.namelist()
            for member, filename in CHECKPOINTS.items():
                info = archive.getinfo(member)
                if not 0 < info.file_size < 90_000_000 or info.is_dir():
                    raise ValueError(f'Unexpected author member: {member}')
                destination = temp / filename
                with archive.open(info) as raw, destination.open('wb') as output:
                    copyfileobj(raw, output, length=1 << 20)
                if member.startswith('gen/'):
                    with destination.open('rb') as generator:
                        if sha256(generator.read(261_958)).hexdigest() != KNOWN_GENERATOR_PREFIX:
                            raise ValueError('Published generator byte prefix changed')
                artifacts[filename] = checkpoint_info(destination, member)
            for info in archive.infolist():
                if Path(info.filename).stem.lower() in {'license', 'licence', 'notice', 'readme'} and info.file_size < 100_000:
                    terms[info.filename] = sha256(archive.read(info)).hexdigest()

        card = temp / 'massspecgym_card.json'
        fetch(MSG_CARD, card, 400_000)
        card_meta = json.loads(card.read_text())
        if card_meta['sha'] != MSG_REVISION or card_meta['cardData']['license'] != 'mit':
            raise ValueError('MassSpecGym published card changed')

        result = dict(status='SEALED_AUTHOR_MSG_SIMULATION',
                      release=dict(readme=README, zip=RELEASE, bytes=download.stat().st_size,
                                   sha256=digest(download), member_names=names, release_terms_files=terms,
                                   weights_statement='Author README releases MSG checkpoints and calls the MSG route open-source. '
                                                     'No separate checkpoint permission inferred from the MIT code license.'),
                      source=dict(commit=COMMIT, url=SOURCE, sha256=digest(repo), bytes=repo.stat().st_size,
                                  license='MIT', selected_files=SOURCE_PINS),
                      training=dict(dataset_card=MSG_CARD, dataset_card_sha256=digest(card), dataset_license='MIT',
                                    workflow='msg_simulation; author config uses observed collision energy and identifies MassSpecGym. '
                                             'Runtime config pins and embedded checkpoint annotation are recorded separately.',
                                    supported_adducts=['[M+H]+'], supported_instruments=['Orbitrap', 'QTOF'],
                                    exact_training_scan_roster_verified=False),
                      checkpoints=artifacts, no_checkpoint_deserialization=True, competition_inputs=False,
                      competition_submission=False, device='CPU')
        for path in (repo, *(temp / name for name in artifacts)):
            path.replace(out / path.name)
        receipt = out / SEAL
        receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print('ICEBERG21_MSG_SIMULATION_SEAL', digest(receipt), flush=True)


def package(out, owner):
    out.mkdir(exist_ok=False, parents=True)
    code = out / 'run.py'
    code.write_bytes(Path(__file__).read_bytes())
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', kernel_type='script', language='python',
                    is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
                    dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(ref=f'{owner}/{SLUG}/1', runtime_sha256=digest(code),
                          metadata_sha256=digest(meta), observer_output=SEAL)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--owner', default='jiyujia')
    arguments = parser.parse_args()
    if arguments.out:
        package(arguments.out, arguments.owner)
    else:
        stage(Path('/kaggle/working'))
