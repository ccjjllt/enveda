"""Measure structural reach from the native Popov reference publication."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from popov_mtb7506_coverage import HERE, LICENSE, PAPER, score_context


SLUG = 'enveda-075-popov-native'
REF = f'jiyujia/{SLUG}-metadata/1'
PMC = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC10384350.1/'
PMC_MANIFEST = 'PMC10384350.1.json'
ARCHIVE = 'metabolites-13-00783-s001.zip'
ARCHIVE_MD5 = '47b4322cabfc92a6cef1e529f7aabdaf'
ARCHIVE_BYTES = 41_899_461
MGF = 'Spectral library.mgf'
MGF_BYTES = 574_454
MGF_CRC32 = 0x59431FD6
EXPECTED_SPECTRA = 191
FIELDS = ('FEATURE_ID', 'SCANS', 'NAME', 'SMILES', 'PEPMASS', 'CHARGE', 'MSLEVEL',
          'RTINSECONDS', 'SOURCE_INSTRUMENT', 'IONMODE', 'ORGANISM', 'DATACOLLECTOR')
SEAL = 'popov_native_metadata_seal.json'
PROJECTION = 'popov_native_structure_metadata.json'
RESULT = 'popov_native_coverage.json'
ROWS = 'popov_native_coverage_rows.json'


def project_mgf(stream):
    from math import isfinite

    rows = []
    block = None
    for line in stream:
        line = line.strip()
        if line == b'BEGIN IONS':
            if block is not None:
                raise ValueError('Nested MGF spectrum')
            block = {}
        elif line == b'END IONS':
            if block is None or not all(block.get(field) for field in FIELDS):
                raise ValueError('Native spectrum missing structure or acquisition metadata')
            mz, retention = float(block['PEPMASS']), float(block['RTINSECONDS'])
            if (not (isfinite(mz) and mz > 0 and isfinite(retention) and retention >= 0)
                    or block['MSLEVEL'] != '2' or block['IONMODE'] != 'Negative'
                    or not re.fullmatch(r'[1-4]-', block['CHARGE'])
                    or block['SOURCE_INSTRUMENT'] != 'LC-ESI-qTof'
                    or block['DATACOLLECTOR'] != 'Roman Popov'):
                raise ValueError('Unexpected source spectrum acquisition metadata')
            rows.append(block)
            block = None
        elif b'=' in line:
            key_bytes, value = line.split(b'=', 1)
            key = key_bytes.decode('ascii')
            if key in FIELDS:
                if block is None or key in block:
                    raise ValueError('Unexpected placement or duplicate MGF metadata key')
                block[key] = value.decode('utf-8').strip()
    if block is not None or len(rows) != EXPECTED_SPECTRA:
        raise ValueError('Unexpected number of complete author MGF spectrum blocks')
    for field in ('FEATURE_ID', 'SCANS', 'NAME'):
        if len({row[field] for row in rows}) != EXPECTED_SPECTRA:
            raise ValueError(f'Native spectrum records do not have unique {field}')
    return rows


def acquire(out):
    from collections import Counter
    from hashlib import md5, sha256
    from io import BytesIO
    from urllib.request import Request, urlopen
    from zipfile import ZipFile

    def fetch(url, limit):
        request = Request(url, headers={'User-Agent': 'Enveda CASMI Popov publication metadata audit'})
        with urlopen(request, timeout=120) as response:
            body = response.read(limit + 1)
        if len(body) > limit:
            raise ValueError(f'Published input exceeds the declared limit: {url}')
        return body

    raw_manifest = fetch(PMC + PMC_MANIFEST, 8_192)
    declared = json.loads(raw_manifest)
    expected_uri = f's3://pmc-oa-opendata/PMC10384350.1/{ARCHIVE}?md5={ARCHIVE_MD5}'
    if (declared['pmcid'] != 'PMC10384350' or declared['version'] != 1
            or 'https://doi.org/' + declared['doi'] != PAPER
            or not declared['is_pmc_openaccess'] or declared['is_retracted']
            or declared['license_code'] != 'CC BY' or expected_uri not in declared['media_urls']):
        raise ValueError('NCBI source manifest does not declare this exact author supplement')
    raw = fetch(PMC + ARCHIVE, ARCHIVE_BYTES)
    if len(raw) != ARCHIVE_BYTES or md5(raw).hexdigest() != ARCHIVE_MD5:
        raise ValueError('Author supplement differs from the NCBI version-1 manifest')
    with ZipFile(BytesIO(raw)) as archive:
        member = archive.getinfo(MGF)
        if member.file_size != MGF_BYTES or member.CRC != MGF_CRC32:
            raise ValueError('Unexpected native MGF member')
        with archive.open(member) as stream:
            rows = project_mgf(stream)

    projection = (json.dumps(rows, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    seal = dict(status='sealed', role='author_native_mgf_metadata', paper=PAPER, license=LICENSE,
                pmc_manifest=PMC + PMC_MANIFEST, pmc_manifest_sha256=sha256(raw_manifest).hexdigest(),
                archive_url=PMC + ARCHIVE, archive_md5=ARCHIVE_MD5, archive_bytes=len(raw),
                archive_sha256=sha256(raw).hexdigest(), mgf_member=MGF, mgf_crc32=f'{MGF_CRC32:08x}',
                mgf_bytes=MGF_BYTES, spectra=len(rows), unique_published_smiles=len({row['SMILES'] for row in rows}),
                ion_modes=dict(Counter(row['IONMODE'] for row in rows)),
                charges=dict(Counter(row['CHARGE'] for row in rows)),
                precursor_mz_range=[min(float(row['PEPMASS']) for row in rows),
                                    max(float(row['PEPMASS']) for row in rows)],
                projected_sha256=sha256(projection).hexdigest(),
                targets_read=False, competition_submission=False, peaks_parsed=False, peaks_emitted=False)
    (out / PROJECTION).write_bytes(projection)
    (out / SEAL).write_text(json.dumps(seal, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(seal, sort_keys=True), flush=True)


def score(inputs, out, pin, label_blob, controls, control_pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal = json.loads(mounted(inputs, REF, SEAL, pin).read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != 'author_native_mgf_metadata'
            or seal['paper'] != PAPER or seal['license'] != LICENSE
            or seal['pmc_manifest'] != PMC + PMC_MANIFEST or seal['archive_url'] != PMC + ARCHIVE
            or seal['archive_md5'] != ARCHIVE_MD5 or seal['archive_bytes'] != ARCHIVE_BYTES
            or seal['mgf_member'] != MGF or seal['mgf_crc32'] != f'{MGF_CRC32:08x}'
            or seal['mgf_bytes'] != MGF_BYTES or seal['spectra'] != EXPECTED_SPECTRA
            or seal['ion_modes'] != {'Negative': EXPECTED_SPECTRA}
            or seal['targets_read'] or seal['competition_submission'] or seal['peaks_parsed'] or seal['peaks_emitted']):
        raise ValueError('Native metadata source declaration differs from the expected author supplement')
    payload = mounted(inputs, REF, PROJECTION, seal['projected_sha256'])
    reference = json.loads(payload.read_bytes())
    if len(reference) != EXPECTED_SPECTRA or len({row['FEATURE_ID'] for row in reference}) != EXPECTED_SPECTRA:
        raise ValueError('Native metadata inventory differs from the sealed run')
    identity = identity_function()
    records, diagnostics = defaultdict(list), Counter(published_rows=len(reference))
    for row in reference:
        key = identity(row['SMILES'])
        if key is None:
            diagnostics['missing_metric_identity'] += 1
            continue
        records[key].append(dict(feature_id=row['FEATURE_ID'], scan=row['SCANS'],
                                 precursor_mz=float(row['PEPMASS']), charge=row['CHARGE'], ionmode=row['IONMODE']))
    provenance = dict(source_ref=REF, source_pin=pin, archive_sha256=seal['archive_sha256'],
                      projected_metadata_sha256=seal['projected_sha256'], source_polarities=seal['ion_modes'],
                      source_charges=seal['charges'], source_unique_raw_smiles=seal['unique_published_smiles'])
    grade_reference(inputs, out, records, dict(diagnostics), provenance, label_blob, controls, control_pins, identity)


def build(out, stage, pin):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('REF', 'PMC', 'PMC_MANIFEST', 'PAPER', 'LICENSE', 'ARCHIVE', 'ARCHIVE_MD5', 'ARCHIVE_BYTES',
                 'MGF', 'MGF_BYTES', 'MGF_CRC32', 'EXPECTED_SPECTRA', 'FIELDS', 'SEAL', 'PROJECTION', 'RESULT', 'ROWS')
    declaration = '\n'.join(f'{name}={globals()[name]!r}' for name in constants)
    header = ("from collections import Counter, defaultdict\nimport json,re\nfrom pathlib import Path\n"
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    common_meta = dict(is_private=True, enable_gpu=False, code_file='run.py', language='python',
                       kernel_type='script', docker_image=common['IMAGE'])
    if stage == 'acquire':
        if pin:
            raise ValueError('Native acquisition only reads public author inputs')
        program = '\n\n'.join((header, declaration, getsource(project_mgf), getsource(acquire), 'acquire(out)'))
        meta = dict(id=REF.rsplit('/', 1)[0], title=SLUG + '-metadata', enable_internet=True,
                    competition_sources=[], dataset_sources=[], kernel_sources=[], **common_meta)
        outputs = [SEAL, PROJECTION]
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', pin or ''):
            raise ValueError('Supply the exact native acquisition seal SHA256 for detached scoring')
        prelude, arguments, sources = score_context(common)
        sources['kernel_sources'].insert(0, REF)
        call = ', '.join(repr(arg) for arg in (pin, *arguments))
        program = '\n\n'.join((header, declaration, *prelude, getsource(score), f'score(inputs, out, {call})'))
        meta = dict(id=f'jiyujia/{SLUG}-coverage', title=SLUG + '-coverage', enable_internet=False,
                    **sources, **common_meta)
        outputs = [RESULT, ROWS]
    compile(program, meta['id'], 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    metadata = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(metadata)
    print(json.dumps(dict(ref=meta['id'] + '/1', outputs=outputs, runtime_sha256=sha256(program.encode()).hexdigest(),
                          metadata_sha256=sha256(metadata.encode()).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('acquire', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pin')
    build(**vars(parser.parse_args()))
