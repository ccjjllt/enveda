"""Audit the two NIH NPAC Round 2 author GNPS exports on Kaggle CPU."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

from li2023_mzvault_acquire import IMAGE


OWNER = 'zhuating'
SLUG = 'enveda-075-npac-round2-author-audit'
VERSION = 2
ROOT_URL = 'https://gnps.ucsd.edu/ProteoSAFe'
PAPER = 'https://doi.org/10.1038/s41467-021-23953-9'
LICENSE = 'https://creativecommons.org/publicdomain/zero/1.0/'
SOURCES = (
    ('bruker_maXis_II', 'MSV000080492', '904e6d42b5024c5cacef6dd86f02b714', 805,
     'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=19f775829ca64928b6b5eeb8476c79ee'),
    ('q_exactive', 'MSV000083472', 'c39d788d30f9408a9e53e68ec84868c6', 1314,
     'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000083472'),
)
SEAL = 'npac_round2_author_audit.json'


def fetch(endpoint, bound, *, form=None, **params):
    url = f'{ROOT_URL}/{endpoint}?{urlencode(params)}'
    data = urlencode(form).encode('ascii') if form is not None else None
    request = Request(url, data=data, headers={'User-Agent': 'CASMI26-NPAC-source-audit/1', 'Accept-Encoding': 'identity'})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=24) as response:
                final = urlsplit(response.geturl())
                if final.scheme != 'https' or final.hostname != 'gnps.ucsd.edu':
                    raise ValueError('Author export redirected outside its GNPS origin')
                payload = response.read(bound + 1)
        except (URLError, OSError) as error:
            if attempt == 1:
                raise RuntimeError(f'{endpoint} {type(error).__name__} {getattr(error, "code", "")}') from None
            sleep(2)
        else:
            if not payload or len(payload) > bound:
                raise ValueError(f'{endpoint} exceeded its response bound')
            return payload


def annotation_class(row):
    relevant = ('Compound_Name', 'Compound_Source', 'SpectrumFile', 'LibraryName', 'LibraryQualityString',
                'UpdateWorkflowName', 'Data_Collector', 'Instrument', 'PI')
    context = ' '.join(str(row.get(field, '')) for field in relevant).casefold()
    if re.search(r'\b(?:nist\w*|metlin|mzcloud)\b', context):
        return 'excluded_source_reference'
    if re.search(r'iin[- ]based\s+on\s*:|iin[- ]based\s*:\s*(?:prop|transfer)|\b(?:propagated|propagation)\b', context):
        return 'network_propagated'
    if re.search(r'iin[- ]based\s*:\s*match', context):
        return 'same_ion_library_match'
    origin = str(row.get('Compound_Source', '')).casefold()
    if re.search(r'\b(?:authentic|pure|reference) standard\b', origin):
        return 'standard_marker_without_scan_verification'
    return 'unresolved_identity_origin'


def canonical_ion(value):
    text = re.sub(r'\s', '', str(value)).upper().replace('−', '-').replace('₄', '4').replace('₂', '2').replace('⁺', '+')
    text = text.replace('[', '').replace(']', '').removesuffix('+')
    return {'M+NH4': '[M+NH4]+', 'M-H2O+H': '[M-H2O+H]+', 'M+H-H2O': '[M-H2O+H]+'}.get(text)


def inspect_mgf(raw):
    counts = Counter()
    block = False
    for original in raw.splitlines():
        line = original.strip()
        if line == b'BEGIN IONS':
            if block:
                raise ValueError('Overlapping MGF blocks')
            block = True
            continue
        if line == b'END IONS':
            if not block:
                raise ValueError('Unexpected end of MGF block')
            block = False
            counts['blocks'] += 1
            continue
        if not block:
            continue
        field, separator, _ = line.partition(b'=')
        if separator and re.fullmatch(rb'[A-Za-z][A-Za-z0-9_# -]{0,39}', field):
            counts['header:' + field.decode('ascii')] += 1
    if block or not counts['blocks']:
        raise ValueError('The author result is not a complete MGF')
    return dict(sorted(counts.items()))


def audit_source(instrument, accession, task, expected, archive):
    record = dict(instrument=instrument, accession=accession, task=task, archive=archive, expected_entries=expected,
                  status_page=f'{ROOT_URL}/status.jsp?task={task}')
    counts, ions, by_adduct, seen, field_counts = Counter(), Counter(), defaultdict(Counter), set(), Counter()
    try:
        raw_zip = fetch('DownloadResult', 6_000_000, task=task, view='group_new_annotations_db',
                        form={'content': 'all', 'format': 'tsv'})
        with ZipFile(BytesIO(raw_zip)) as result:
            member = f'ADD-BATCH-ANNOTATED-{task[:8]}-group_new_annotations_db-main.tsv'
            matches = [entry for entry in result.infolist() if entry.filename == member]
            if len(matches) != 1 or matches[0].file_size > 8_000_000:
                raise ValueError('Missing, duplicated or oversized exact annotation table')
            raw_table = result.read(matches[0])
        reader = csv.DictReader(StringIO(raw_table.decode('utf-8-sig')), delimiter='\t')
        rows = list(reader)
        record.update(metadata_sha256=sha256(raw_table).hexdigest(), metadata_bytes=len(raw_table),
                      metadata_archive_member=member, downloaded_metadata_rows=len(rows), columns=reader.fieldnames)
        required = {'Compound_Name', 'Compound_Source', 'SpectrumID', 'Adduct'}
        if len(rows) != expected or not required <= set(reader.fieldnames or []):
            raise ValueError('Author annotation table is incomplete or differs from publication')
        for row in rows:
            spectrum_id = str(row.get('SpectrumID', ''))
            if spectrum_id in seen or not re.fullmatch(r'CCMSLIB\d+', spectrum_id):
                raise ValueError('Missing or duplicated public annotation identifier')
            seen.add(spectrum_id)
            category = annotation_class(row)
            counts[category] += 1
            if category == 'excluded_source_reference':
                continue
            field_counts.update(key for key, value in row.items() if value not in ('', None, 'N/A'))
            ions[str(row.get('Adduct', ''))] += 1
            ion = canonical_ion(row.get('Adduct'))
            if ion:
                by_adduct[ion][category] += 1
        record.update(annotation_classes=dict(counts), all_labelled_ions=dict(ions),
                      target_ion_annotation_classes={ion: dict(count) for ion, count in by_adduct.items()},
                      populated_fields=dict(field_counts))
        pointer = fetch('result_json.jsp', 8_192, task=task, view='download_library_mgf')
        path = json.loads(pointer)['blockData']
        if not isinstance(path, str) or not re.fullmatch(r'new_spectra_mgf/[a-f0-9]{32}\.mgf', path):
            raise ValueError('Unexpected author MGF path')
        raw_mgf = fetch('DownloadResultFile', 18_000_000, task=task, file=path)
        mgf_counts = inspect_mgf(raw_mgf)
        record.update(mgf_sha256=sha256(raw_mgf).hexdigest(), mgf_bytes=len(raw_mgf),
                      mgf_path=path, mgf_counts=mgf_counts)
        if mgf_counts['blocks'] != expected:
            raise ValueError('Author MGF block count differs from the annotation table')
    except (BadZipFile, RuntimeError, ValueError, KeyError, TypeError, csv.Error) as error:
        record.update(status='partial', error=f'{type(error).__name__}: {error}')
    else:
        record['status'] = 'audited'
    return record


def acquire(out):
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    for source in SOURCES:
        print(f'Auditing author job {source[2]} ({source[1]})', flush=True)
        sources.append(audit_source(*source))
    status = 'audited' if all(entry['status'] == 'audited' for entry in sources) else 'partial'
    result = dict(status=status, paper=PAPER, acquisition_archives_license=LICENSE, sources=sources,
                  policy='Only annotation tables and processed MGF headers from the two author ADD-BATCH-ANNOTATED jobs. '
                         'Author library-similarity matches and propagated annotations are separate classes. '
                         'Commercial or a standard marker without independently linked physical scan and sample identity '
                         'does not count as a direct authentic standard. NIST, METLIN and mzCloud markers are excluded '
                         'before tallying adducts. No numeric peak parsing, private benchmark, raw archive, or library ingest.',
                  standards_admitted=0, peaks_exported=False, raw_tables_exported=False,
                  competition_submission=False, competition_input_read=False)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': status, 'sources': [entry['status'] for entry in sources]}, allow_nan=False), flush=True)


def build(out):
    imports = ('from collections import Counter, defaultdict\nimport csv\nfrom hashlib import sha256\n'
               'from io import BytesIO, StringIO\nimport json, re\nfrom pathlib import Path\nfrom time import sleep\n'
               'from urllib.error import URLError\nfrom urllib.parse import urlencode, urlsplit\n'
               'from urllib.request import Request, urlopen\nfrom zipfile import BadZipFile, ZipFile')
    constants = ('ROOT_URL', 'PAPER', 'LICENSE', 'SOURCES', 'SEAL')
    runtime = '\n\n'.join((imports, '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
                           *(getsource(function) for function in (fetch, annotation_class, canonical_ion, inspect_mgf,
                                                                 audit_source, acquire)),
                           'acquire(Path("/kaggle/working"))\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
                    dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    manifest = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(manifest)
    return dict(ref=f'{OWNER}/{SLUG}/{VERSION}', device='CPU', private=True, internet=True, outputs=[SEAL],
                dataset_sources=[], kernel_sources=[], competition_sources=[], competition_submission=False,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(manifest.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
