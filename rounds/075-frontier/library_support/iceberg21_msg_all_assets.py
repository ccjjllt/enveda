"""Stage and audit the author's full-MassSpecGym ICEBERG release on Kaggle."""

import argparse
import inspect
import json
from pathlib import Path

from iceberg21_msg_simulation import COMMIT, IMAGE, MSG_CARD, MSG_REVISION, README, SOURCE, SOURCE_PINS, digest, fetch
from iceberg21_msg_simulation import RELEASE as SIMULATION_RELEASE


SLUG = 'enveda-075-wave15-iceberg-msg-all-assets'
RELEASE = ('https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ'
           '?dl=1&rlkey=f1n6pbzx94g1k2el2wcbmee61')
SEAL = 'iceberg21_msg_all_assets.json'
SIMULATION_PINS = {
    'gen/best.ckpt': '957d9eae16dacd5b88aa1d38c0493f10b4ed56d60c1d254181028965efe2d70d',
    'inten_contr/best.ckpt': '0a9479b4a695e3158d79848134894b701e37dc60ecb0ee4d947e67e587a6b343',
}


RUNNER = '''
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


def describe(path, member):
    with ZipFile(path) as checkpoint:
        expected = [info for info in checkpoint.infolist() if info.filename.endswith('/data.pkl')]
        if len(expected) != 1 or expected[0].file_size > 2_000_000:
            raise ValueError(f'Unexpected checkpoint metadata: {member}')
        raw = checkpoint.read(expected[0])
        if not any('/data/' in name for name in checkpoint.namelist()):
            raise ValueError(f'No tensor storage in {member}')
    strings = {value for _, value, _ in pickletools.genops(raw) if isinstance(value, str)}
    lineage = sorted(value for value in strings if re.search(r'msg[_-](?:all|known_ce|simulation)', value, re.I))
    foreign = sorted(value for value in strings if re.search(r'(?:nist[^ ]{0,8}/|/nist\\d+)', value, re.I))
    if foreign:
        raise ValueError(f'Checkpoint references a restricted dataset: {member}, {foreign}')
    ions = sorted(value for value in strings if re.fullmatch(r'\\[[12]?M[^]]{0,40}\\]\\d?[+-]', value))
    instruments = sorted({'Orbitrap', 'QTOF', 'timsTOF', 'FTICR', 'HCD'} & strings)
    return dict(member=member, bytes=path.stat().st_size, sha256=digest(path),
                metadata_sha256=sha256(raw).hexdigest(), lineage=lineage,
                encoded_ion_tokens=ions, encoded_instrument_tokens=instruments)


def checkpoint_roles(artifacts):
    generators = {name: a for name, a in artifacts.items()
                  if any('gen' in part.lower() for part in Path(name).parts)}
    intensities = {name: a for name, a in artifacts.items()
                   if any('inten' in part.lower() for part in Path(name).parts)}
    if not generators or not intensities:
        raise ValueError('The release lacks a named generator or intensity checkpoint')
    return dict(generator=list(generators), intensity=list(intensities))


def tensor_storage(path):
    with ZipFile(path) as checkpoint:
        names = sorted(name for name in checkpoint.namelist() if re.search(r'/data/[0-9]+$', name))
        if not names:
            raise ValueError(f'No comparable tensor storage in {path.name}')
        return {name.rsplit('/', 1)[-1]: sha256(checkpoint.read(name)).hexdigest() for name in names}


def compare_simulation(work, files, staged):
    archive = work / 'msg_simulation.zip'
    fetch(SIMULATION_RELEASE, archive, 120_000_000)
    result = {}
    with ZipFile(archive) as package:
        for member, pin in SIMULATION_PINS.items():
            previous = work / ('reference_' + member.replace('/', '_'))
            with package.open(member) as handle, previous.open('wb') as output:
                copyfileobj(handle, output, 1 << 20)
            if digest(previous) != pin:
                raise ValueError(f'Previous public checkpoint changed: {member}')
            stored = tensor_storage(staged[files[member]['output']])
            old = tensor_storage(previous)
            result[member] = dict(storages=len(stored), previous_storages=len(old),
                                  identical_at_same_index=stored == old,
                                  identical_storage_hash_multisets=sorted(stored.values()) == sorted(old.values()),
                                  differing_indices=sum(stored.get(i) != old.get(i) for i in stored.keys() | old.keys()))
    return result


def stage(out):
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        repo = work / 'ms_pred_iceberg21_source.zip'
        fetch(SOURCE, repo, 120_000_000)
        root = f'ms-pred-{COMMIT}/'
        config_paths = {}
        with ZipFile(repo) as source:
            for name, expected in SOURCE_PINS.items():
                if sha256(source.read(root + name)).hexdigest() != expected:
                    raise ValueError(f'Author source changed: {name}')
            for info in source.infolist():
                name = info.filename.removeprefix(root)
                if name.startswith(('configs/iceberg/msg_all/', 'run_scripts/iceberg/msg_all/')) and not info.is_dir():
                    raw = source.read(info)
                    config_paths[name] = sha256(raw).hexdigest()
            if not any(name.startswith('configs/') for name in config_paths):
                raise ValueError('Pinned source lacks the author msg_all configuration')
        print('[iceberg-all] source and configs verified', len(config_paths), flush=True)

        card = work / 'massspecgym_card.json'
        fetch(MSG_CARD, card, 400_000)
        card_meta = json.loads(card.read_text())
        if card_meta['sha'] != MSG_REVISION or card_meta['cardData']['license'] != 'mit':
            raise ValueError('Unexpected MassSpecGym dataset revision or card license')

        download = work / 'msg_all.zip'
        fetch(RELEASE, download, 190_000_000)
        print('[iceberg-all] checkpoint package received', download.stat().st_size, flush=True)
        files, terms, staged = {}, {}, {}
        with ZipFile(download) as package:
            names = package.namelist()
            checkpoints = [x for x in package.infolist() if not x.is_dir() and x.filename.lower().endswith('.ckpt')]
            if not 2 <= len(checkpoints) <= 12:
                raise ValueError(f'Unexpected release checkpoint list: {names}')
            for i, info in enumerate(checkpoints, 1):
                if not 0 < info.file_size < 150_000_000:
                    raise ValueError(f'Unexpected checkpoint size: {info.filename}')
                basename = re.sub(r'[^A-Za-z0-9_]+', '_', Path(info.filename).with_suffix('').as_posix()).strip('_')
                path = work / f'iceberg21_msg_all_{i:02d}_{basename}.ckpt'
                with package.open(info) as handle, path.open('wb') as output:
                    copyfileobj(handle, output, 1 << 20)
                files[info.filename] = dict(output=path.name, **describe(path, info.filename))
                staged[path.name] = path
            for info in package.infolist():
                if Path(info.filename).stem.lower() in {'license', 'licence', 'notice', 'readme'} and info.file_size < 100_000:
                    terms[info.filename] = sha256(package.read(info)).hexdigest()
        roles = checkpoint_roles(files)
        known_base = ((name, desc) for name, desc in files.items() if 'known_ce' in name.lower())
        lineage_confirmed = any(any('msg_all' in text.lower() for text in desc['lineage'])
                                for desc in files.values())
        result = dict(status='SEALED_AUTHOR_MSG_ALL', competition_inputs=False, competition_submission=False,
            checkpoint_deserialization=False,
            release=dict(readme=README, zip=RELEASE, sha256=digest(download), bytes=download.stat().st_size,
                         terms_files=terms, members=names),
            source=dict(commit=COMMIT, url=SOURCE, sha256=digest(repo), configs=config_paths),
            training=dict(dataset=MSG_CARD, dataset_card_sha256=digest(card), dataset_license='MIT',
                          checkpoint_has_msg_all_lineage_token=lineage_confirmed,
                          known_ce_named_members=[name for name, _ in known_base], exact_training_scan_roster_verified=False,
                          notes='Ion tokens describe serialized metadata. Actual training coverage requires the training roster.'),
            roles=roles, checkpoints=files)
        if COMPARE:
            result['comparison_against_msg_simulation'] = compare_simulation(work, files, staged)
            print('[iceberg-all] TENSOR-COMPARISON', json.dumps(result['comparison_against_msg_simulation']), flush=True)
        for name, path in staged.items():
            path.replace(out / name)
        repo.replace(out / repo.name)
        seal = out / SEAL
        seal.write_text(json.dumps(result, indent=2, sort_keys=True) + '\\n')
        print('[iceberg-all] SEALED', digest(seal), json.dumps(roles, sort_keys=True), flush=True)


stage(Path('/kaggle/working'))
'''


def package(out, owner, compare=False):
    constants = dict(COMMIT=COMMIT, SOURCE=SOURCE, README=README, RELEASE=RELEASE, MSG_CARD=MSG_CARD,
                     MSG_REVISION=MSG_REVISION, SOURCE_PINS=SOURCE_PINS, SEAL=SEAL, COMPARE=compare,
                     SIMULATION_RELEASE=SIMULATION_RELEASE, SIMULATION_PINS=SIMULATION_PINS)
    prefix = '\n'.join(f'{k} = {v!r}' for k, v in constants.items())
    module = '\n\n'.join(inspect.getsource(fn) for fn in (digest, fetch))
    entry = prefix + '\n\n' + module + '\n\n' + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=IMAGE,
                    competition_sources=[], dataset_sources=[], kernel_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', default='zhuating')
    parser.add_argument('--compare-msg-simulation', action='store_true')
    args = parser.parse_args()
    package(args.out, args.owner, compare=args.compare_msg_simulation)
