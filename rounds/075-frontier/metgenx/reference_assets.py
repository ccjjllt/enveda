"""Prepare the author's training-fold spectra and exact MetGenX fingerprint runtime."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from math import isfinite
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

from acquire import IMAGE, RECORD, ZIP_URL, ZIP_BYTES, PUBLISHER_MD5, COMMIT, RAW, digest, response, fetch, extract_member


SLUG = 'enveda-075-metgenx-msg-reference-assets'
SEAL = 'metgenx_msg_reference_manifest.json'
TRAIN_NAME = 'metgenx_msg_train.tsv.gz'
TABLE_MEMBER = 'MassSpecGym/MassSpecGym.tsv'
TABLE_ENTRY = (24583125, 83853024, 262334768, 0xffb357c1)
INDEX_MEMBER = 'MassSpecGym/MassSpecGym_weights/results_weights/generation/Fingerprints.tsv'
INDEX_ENTRY = (493815090, 268798, 641154, 0xf9bfdce5)
INDEX_SHA = '0b7c9f41831c483fc7d86897ca9a5ad92b174cfd12708fde2e7c22c844987472'
SOURCE_COLUMNS = ('identifier', 'mzs', 'intensities', 'smiles', 'inchikey', 'formula', 'precursor_formula',
                  'parent_mass', 'precursor_mz', 'adduct', 'instrument_type', 'collision_energy', 'fold',
                  'simulation_challenge')
TRAIN_COLUMNS = ('identifier', 'smiles', 'inchikey', 'formula', 'precursor_mz', 'adduct', 'mzs', 'intensities',
                 'collision_energy', 'instrument', 'fold')
JAR_NAME = 'metgenx_msg_fingerprinter.jar'
JAR_PATH = 'Model/Fingerprints/fingerprint-wrapper/target/fingerprint-wrapper-bin-0.5.2.jar'
JAR_SHA1 = 'fe6e34e157a078c2a2e79d02f49c6bbce53352b7'
JAR_SIZE = 37150597
CONFIG_NAME = 'metgenx_msg_fingerprinter_config.json'
JAVA_NAME = 'metgenx_msg_java17.tar.gz'
JAVA_URL = ('https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.13%2B11/'
            'OpenJDK17U-jre_x64_linux_hotspot_17.0.13_11.tar.gz')
JAVA_SHA = '4086cc7cb2d9e7810141f255063caad10a8a018db5e6b47fa5394c506ab65bff'
JAVA_HOME = 'jdk-17.0.13+11-jre'
WHEEL_NAME = 'JPype1-1.5.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl'
WHEEL_URL = ('https://files.pythonhosted.org/packages/17/1e/'
             '7728ae8fb41e8fbf3a7309f8936d07b0b1622f2860733df0e7ec30b1ce76/' + WHEEL_NAME)
WHEEL_SHA = '5ef976e0f3b2e9604469f449f30bb2031941a159a0637f4c16adb2c5076f3e81'


def write_training_fold(source, dest):
    counts = Counter()
    seen = set()
    with (source.open(encoding='utf-8', newline='') as input_file,
          dest.open('wb') as output_file,
          gzip.GzipFile(filename='', mode='wb', compresslevel=5, fileobj=output_file, mtime=0) as encoded,
          io.TextIOWrapper(encoded, encoding='utf-8', newline='') as text):
        reader = csv.DictReader(input_file, delimiter='\t')
        if tuple(reader.fieldnames or ()) != SOURCE_COLUMNS:
            raise ValueError('Unexpected author MassSpecGym TSV header')
        writer = csv.writer(text, delimiter='\t', lineterminator='\n')
        writer.writerow(TRAIN_COLUMNS)
        for row in reader:
            fold = row['fold']
            if fold not in ('train', 'val', 'test'):
                raise ValueError(f'Unexpected author fold at input line {reader.line_num}')
            counts[fold] += 1
            if fold != 'train':
                continue
            ident = row['identifier']
            if None in row or not all(row[k] for k in ('identifier', 'smiles', 'inchikey', 'formula')) or ident in seen:
                raise ValueError(f'Missing or repeated author training fields at input line {reader.line_num}')
            seen.add(ident)
            precursor = float(row['precursor_mz'])
            mzs = [float(peak) for peak in row['mzs'].split(',')]
            intensities = [float(peak) for peak in row['intensities'].split(',')]
            if (not isfinite(precursor) or precursor <= 0 or len(mzs) != len(intensities)
                    or any(not isfinite(mz) or mz <= 0 for mz in mzs)
                    or any(not isfinite(value) or value < 0 for value in intensities)):
                raise ValueError(f'Invalid author training spectrum at input line {reader.line_num}')
            writer.writerow((ident, row['smiles'], row['inchikey'], row['formula'], row['precursor_mz'], row['adduct'],
                             json.dumps(mzs, separators=(',', ':')), json.dumps(intensities, separators=(',', ':')),
                             row['collision_energy'], row['instrument_type'], fold))
    if not all(counts[fold] for fold in ('train', 'val', 'test')) or len(seen) != counts['train']:
        raise ValueError('The author fold census is incomplete')
    return dict(counts)


def acquire_fingerprinter(root):
    jar = root / JAR_NAME
    blob_hash = sha1(f'blob {JAR_SIZE}\0'.encode(), usedforsecurity=False)
    size = 0
    with response(RAW + JAR_PATH) as download, jar.open('wb') as dest:
        for block in iter(lambda: download.read(1 << 20), b''):
            size += len(block)
            if size > JAR_SIZE:
                raise ValueError('Author JAR is larger than the pinned Git blob')
            blob_hash.update(block)
            dest.write(block)
    if size != JAR_SIZE or blob_hash.hexdigest() != JAR_SHA1:
        raise ValueError('Author JAR does not match the pinned Git blob')
    with ZipFile(jar) as archive:
        if 'ch/moduled/fingerprintwrapper/FingerprintUtil.class' not in archive.namelist():
            raise ValueError('Author JAR does not contain the expected fingerprint class')

    table = root / 'author_fingerprint_indices.tsv'
    extract_member(INDEX_MEMBER, INDEX_ENTRY, table)
    if digest(table)['sha256'] != INDEX_SHA:
        raise ValueError('The author fingerprint index table changed')
    with table.open(encoding='utf-8', newline='') as index_file:
        indices = [int(row['absoluteIndex']) for row in csv.DictReader(index_file, delimiter='\t')]
    if len(indices) != 3878 or indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= 8925:
        raise ValueError('Unexpected active fingerprint subset')

    fetch(JAVA_URL, root / JAVA_NAME, JAVA_SHA)
    fetch(WHEEL_URL, root / WHEEL_NAME, WHEEL_SHA)
    java_dir = root / 'java_checkout'
    java_dir.mkdir()
    with tarfile.open(root / JAVA_NAME) as archive:
        archive.extractall(java_dir, filter='data')
    java_path = f'{JAVA_HOME}/bin/java'
    jvm_path = f'{JAVA_HOME}/lib/server/libjvm.so'
    if not (java_dir / java_path).is_file() or not (java_dir / jvm_path).is_file():
        raise ValueError('Pinned Temurin archive did not contain the expected Linux layout')
    version = subprocess.run([str(java_dir / java_path), '-version'], capture_output=True, text=True,
                             timeout=15, check=True).stderr.splitlines()[0]
    subprocess.run([str(java_dir / java_path), '-Xmx512m', '-jar', str(jar)],
                   capture_output=True, timeout=70, check=True)

    config = dict(base_bits=8925, bits=3878, bit_order='little', absolute_indices=indices,
                  java_home_directory=JAVA_HOME, java_executable=java_path, jvm_relative_path=jvm_path,
                  jar=JAR_NAME, java=JAVA_NAME, jpype_wheel=WHEEL_NAME, java_version=version)
    (root / CONFIG_NAME).write_text(json.dumps(config, indent=2) + '\n')
    return dict(bits=3878, base_bits=8925, bit_order='little', jar=JAR_NAME, config=CONFIG_NAME,
                jar_source=RAW + JAR_PATH, jar_git_blob_sha1=JAR_SHA1, index_member=INDEX_MEMBER,
                index_sha256=INDEX_SHA, java=JAVA_NAME, java_version=version,
                jpype_wheel=WHEEL_NAME, java_smoke='Author JAR default fingerprint computation exited successfully')


def acquire_references(out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='metgenx-msg-references-') as tmp:
        root = Path(tmp)
        author = root / 'author_msg.tsv'
        extract_member(TABLE_MEMBER, TABLE_ENTRY, author)
        counts = write_training_fold(author, root / TRAIN_NAME)
        author_proof = dict(member=TABLE_MEMBER, crc32=f'{TABLE_ENTRY[-1]:08x}', **digest(author))
        author.unlink()
        fingerprinter = acquire_fingerprinter(root)
        names = (TRAIN_NAME, JAR_NAME, CONFIG_NAME, JAVA_NAME, WHEEL_NAME)
        files = {name: digest(root / name) for name in names}
        for name in names:
            stage = out / (name + '.part')
            shutil.move(root / name, stage)
            stage.replace(out / name)

        seal = dict(status='sealed', fold='train', source_record=RECORD, author_commit=COMMIT,
                    source_archive_bytes=ZIP_BYTES, source_archive_md5_metadata_only=PUBLISHER_MD5,
                    upstream_tsv=author_proof, source_fold_counts=counts, training_spectra=counts['train'],
                    output_columns=TRAIN_COLUMNS, spectra_encoding='numeric JSON arrays in TSV cells',
                    full_zip_acquired=False, nontraining_rows_exported=0, candidate_labels_exported=0,
                    default_nist_members_acquired=False, private_research=True, competition_submission=False,
                    fingerprinter=fingerprinter, files=files)
        stage = out / (SEAL + '.part')
        stage.write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
        stage.replace(out / SEAL)
        print(json.dumps(dict(training_spectra=counts['train'], fingerprint_bits=3878, files=sorted(files))), flush=True)


def package(out):
    import inspect
    import acquire as shared

    prefix = 'from acquire import IMAGE, RECORD, ZIP_URL, ZIP_BYTES, PUBLISHER_MD5, COMMIT, RAW, digest, response, fetch, extract_member'
    constants = ('IMAGE', 'RECORD', 'ZIP_URL', 'ZIP_BYTES', 'PUBLISHER_MD5', 'COMMIT', 'RAW')
    helpers = '\n\n'.join(inspect.getsource(getattr(shared, name)) for name in ('digest', 'response', 'fetch', 'extract_member'))
    declarations = '\n'.join(f'{name} = {getattr(shared, name)!r}' for name in constants)
    source = Path(__file__).read_text()
    source = source.replace(prefix + '\n', declarations + '\n\n' + helpers + '\n', 1)
    compile(source, str(out / 'run.py'), 'exec')
    out.mkdir(parents=True, exist_ok=False)
    payload = source.encode()
    (out / 'run.py').write_bytes(payload)
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                    competition_sources=[], dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(id=metadata['id'], runtime_sha256=sha256(payload).hexdigest(), seal=SEAL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('package', 'acquire'), nargs='?', default='acquire')
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working'))
    args = parser.parse_args()
    if args.stage == 'package':
        print(json.dumps(package(args.out)))
    else:
        acquire_references(args.out)
