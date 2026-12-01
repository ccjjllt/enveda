"""Inspect author-declared public files for independent natural-product timsTOF acquisitions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import unescape
from inspect import getsource
import json
from pathlib import Path, PurePosixPath
import re

from pluskal_v80_acquisition_archive import write_package


OWNER = 'zhuating'
SLUG = 'enveda-075-independent-timstof-deposits'
RESULT = 'independent_timstof_deposits.json'
CAP = 2_500_000
PUBLIC_LICENSE = {'cc0-1.0', 'cc-by-4.0', 'cc-by-nc-4.0'}
AUTHOR_ARTICLES = {
    'botryotrichum': 'https://doi.org/10.1038/s41598-026-52958-x',
    'acyl_amide': 'https://doi.org/10.1128/msystems.00839-26',
    'muscat_fermentation': 'https://www.sciencedirect.com/science/article/pii/S0308814626002487',
}
ZENODO_API = 'https://zenodo.org/api/records/19733366'
DATACITE_API = 'https://api.datacite.org/dois/10.5281/zenodo.19733366'
MASSIVE = 'https://massive.ucsd.edu/ProteoSAFe/'
MASSIVE_FILELIST = 'https://massiveproxy.gnps2.org/ftpfilelog/datasets/'
MASSIVE_ACCESSIONS = {'acyl_amide': 'MSV000095216', 'muscat_fermentation': 'MSV000099152'}
ACQUISITION = re.compile(r'(?i)(?:pasef|timstof|timsmetabo|pro[ _-]*2|retain|retention|(?<![A-Za-z])std|'
                         r'standard|pure|isolate|reference|tortoisellide|cryptosphaerolide|grahamimycin|cochliodinol)')


def lookup(url):
    try:
        with requests.get(url, headers={'Accept': 'application/json,text/plain,text/html', 'Connection': 'close'},
                          timeout=(9, 18), stream=True) as response:
            raw = response.raw.read(CAP + 1, decode_content=True)
            stats = dict(status=response.status_code, bytes=min(len(raw), CAP), cap_exceeded=len(raw) > CAP,
                         endpoint=response.url, media_type=response.headers.get('Content-Type'))
            if not response.ok or len(raw) > CAP:
                return stats, None
            stats['sha256'] = sha256(raw).hexdigest()
            return stats, raw.decode('utf-8', errors='strict')
    except (requests.RequestException, HTTPError, UnicodeError, OSError) as error:
        return dict(error_type=type(error).__name__), None


def zenodo():
    result = {'endpoints': {}, 'public_file_roster': False}
    for name, url in (('zenodo', ZENODO_API), ('datacite', DATACITE_API)):
        response, raw = lookup(url)
        result['endpoints'][name] = response
        if raw is None:
            continue
        try:
            data = json.loads(raw)
            if name == 'datacite':
                result['datacite'] = {key: data['data']['attributes'][key] for key in ('titles', 'rightsList', 'url')}
                continue
            metadata = data['metadata']
            license_id = (metadata.get('license') or {}).get('id', '').casefold()
            rights_ids = {right.get('id', '').casefold() for right in metadata.get('rights', [])}
            result.update(title=metadata['title'], record_id=data['id'], access_right=metadata.get('access_right'),
                          licenses=sorted(({license_id} | rights_ids) - {''}))
            if data['id'] != 19733366 or not ({license_id} | rights_ids) & PUBLIC_LICENSE:
                continue
            result['files'] = [dict(filename=file['key'], size=file['size'], checksum=file['checksum'],
                                    possible_pure_or_native=bool(ACQUISITION.search(file['key'])))
                               for file in data.get('files', [])]
            result['public_file_roster'] = True
        except (ValueError, TypeError, KeyError, AttributeError):
            response['parse_failed'] = True
    return result


def massive(study, accession):
    result = {'accession': accession, 'endpoints': {}}
    entry = MASSIVE + f'dataset.jsp?accession={accession}'
    # This DOI-linked author page supplies the precise file-browser task for the acyl-amide deposit.
    if study == 'acyl_amide':
        entry = MASSIVE + 'dataset.jsp?task=a682622f3b464c7da6b130c62cd4c32e'
    status, html = lookup(entry)
    result['endpoints']['summary'] = status
    task = None
    if html:
        task = re.search(r'dataset_files\.jsp\?task=([0-9a-f]{32})', html)
        result['summary_cc0'] = 'creativecommons.org/publicdomain/zero/1.0' in html
        result['summary_instruments'] = sorted(set(re.findall(
            r'(?i)\b(?:Orbitrap Exploris [0-9]+|timsTOF(?: (?:Pro 2|Pro|HT|fleX))?|timsMetabo)\b', html)))
    if task:
        filelist, html = lookup(MASSIVE + f'dataset_files.jsp?task={task[1]}')
        result['endpoints']['file_browser'] = filelist
        marker = 'var dataset_files = '
        if html and marker in html:
            try:
                descriptor = f'f.{accession}/'
                data, _ = json.JSONDecoder().raw_decode(html.split(marker, 1)[1].lstrip())
                paths = [row['file_descriptor'].removeprefix(descriptor) for row in data['row_data']
                         if row.get('type') == 'File' and row.get('file_descriptor', '').startswith(descriptor)]
                result['browser_files'] = len(paths)
                result['browser_extensions'] = dict(Counter(PurePosixPath(path).suffix.casefold() for path in paths))
                candidates = [path for path in paths if ACQUISITION.search(path)]
                result['browser_candidate_count'] = len(candidates)
                result['browser_candidate_examples'] = sorted(candidates)[:20]
            except (ValueError, TypeError, KeyError):
                result['endpoints']['file_browser']['parse_failed'] = True
    status, files = lookup(MASSIVE_FILELIST + f'{accession}/files?format=txt')
    result['endpoints']['gnps_ftplog'] = status
    if files and not files.lstrip().lower().startswith(('<!doctype', '<html')):
        rows = [unescape(line) for line in files.splitlines() if line.strip()]
        result['ftplog_rows'] = len(rows)
        candidates = [row for row in rows if ACQUISITION.search(row)]
        result['ftplog_candidate_count'] = len(candidates)
        result['ftplog_candidate_examples'] = sorted(candidates)[:20]
    return result


def run():
    with ThreadPoolExecutor(max_workers=3) as workers:
        botryotrichum = workers.submit(zenodo)
        others = {name: workers.submit(massive, name, accession) for name, accession in MASSIVE_ACCESSIONS.items()}
        sources = dict(botryotrichum=botryotrichum.result(), **{name: future.result() for name, future in others.items()})
    result = dict(status='inventory_complete', competition_submission=False, production_admitted=0,
                  spectra_read=False, source_articles=AUTHOR_ARTICLES, sources=sources)
    (Path('/kaggle/working') / RESULT).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


def build(out):
    imports = ('from collections import Counter\nfrom concurrent.futures import ThreadPoolExecutor\n'
               'from hashlib import sha256\nfrom html import unescape\nimport json,re\n'
               'from pathlib import Path,PurePosixPath\nimport requests\nfrom urllib3.exceptions import HTTPError')
    names = ('CAP', 'PUBLIC_LICENSE', 'AUTHOR_ARTICLES', 'ZENODO_API', 'DATACITE_API', 'MASSIVE',
             'MASSIVE_FILELIST', 'MASSIVE_ACCESSIONS', 'RESULT')
    source = '\n\n'.join((imports, '\n'.join(f'{name}={globals()[name]!r}' for name in names),
                           f'ACQUISITION = re.compile({ACQUISITION.pattern!r})',
                           *map(getsource, (lookup, zenodo, massive, run)), 'run()')) + '\n'
    compile(source, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_internet=True, enable_gpu=False, dataset_sources=[], kernel_sources=[],
                    competition_sources=[])
    result = write_package(out, metadata, source.encode(), dict(observer_output=RESULT, metadata_only=True))
    result['internet'] = metadata['enable_internet']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
