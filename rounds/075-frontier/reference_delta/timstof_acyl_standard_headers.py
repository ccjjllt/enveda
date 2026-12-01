"""Verify the native acquisition metadata of the author's two acyl-amide standard mixtures."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package


OWNER = 'zhuating'
SLUG = 'enveda-075-timstof-acyl-standard-headers'
RESULT = 'timstof_acyl_standard_headers.json'
HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
INVENTORY = '075-independent-timstof-deposits-2026-11-30.json'
INVENTORY_PIN = 'd3fcfcf814191d40413eaa9cd8ea412d126102c888d2c545ae3db31f032296cc'
DATASET = 'MSV000095216'
TASK = 'a682622f3b464c7da6b130c62cd4c32e'
ROOT = 'updates/2025-01-21_victoriadeleray_3bb84fd2/peak/'
PATHS = tuple(ROOT + f'synthetic_std_mix_{num}.mzML' for num in (1, 2))
MAX_BYTES = 1_048_576


def scan_metadata(raw):
    reader = XMLPullParser(events=('start', 'end'))
    reader.feed(raw)
    stack, instrument, acquisition_sources = [], [], []
    levels, polarity, energies = Counter(), Counter(), Counter()
    standard_spectrum_list_count = None
    for event, element in reader.read_events():
        tag = element.tag.rsplit('}', 1)[-1]
        if event == 'end':
            stack.pop()
            continue
        stack.append(tag)
        if tag == 'sourceFile':
            acquisition_sources.append(dict(name=element.get('name'), cv=[]))
        if tag == 'spectrumList':
            standard_spectrum_list_count = int(element.get('count', 0))
        if tag != 'cvParam':
            continue
        accession, name, value, units = (element.get(key, '') for key in ('accession', 'name', 'value', 'unitName'))
        if 'instrumentConfiguration' in stack:
            instrument.append(dict(accession=accession, name=name, value=value))
        if 'sourceFile' in stack:
            acquisition_sources[-1]['cv'].append(dict(accession=accession, name=name))
        if 'spectrum' in stack:
            if accession == 'MS:1000511':
                levels[value] += 1
            elif accession in {'MS:1000129', 'MS:1000130'}:
                polarity[name] += 1
            elif accession in {'MS:1000045', 'MS:1000138'}:
                energies[f'{value} {units or name}'] += 1
    if standard_spectrum_list_count is None or not instrument:
        raise ValueError('The author prefix has no mzML instrument and spectrum list')
    return dict(instrument_cv=instrument, source_files=acquisition_sources, ms_level_prefix=dict(levels),
                polarity_prefix=dict(polarity), collision_energy_prefix=dict(energies),
                spectra_list_count=standard_spectrum_list_count)


def fetch(path):
    official = 'https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile'
    proxy = f'https://massiveproxy.gnps2.org/massiveproxy/{DATASET}/{quote(path)}'
    params = {'file': f'f.{DATASET}/{path}', 'forceDownload': 'true'}
    result = dict(path=path, attempts=[])
    for endpoint, query in ((official, params), (proxy, None)):
        entry = dict(source=endpoint)
        result['attempts'].append(entry)
        try:
            with requests.get(endpoint, params=query, stream=True, timeout=(9, 22),
                              headers={'Range': f'bytes=0-{MAX_BYTES - 1}', 'Accept-Encoding': 'identity'}) as response:
                entry.update(status=response.status_code, content_range=response.headers.get('Content-Range'),
                             advertised_bytes=response.headers.get('Content-Length'), host=urlparse(response.url).hostname)
                response.raise_for_status()
                raw = response.raw.read(MAX_BYTES, decode_content=True)
            if not (raw.startswith(b'<?xml') or raw.startswith(b'<mzML') or raw.startswith(b'<indexedmzML')):
                raise ValueError('The author endpoint did not return an mzML header')
            result.update(prefix_bytes=len(raw), prefix_sha256=sha256(raw).hexdigest(), **scan_metadata(raw))
            return result
        except (requests.RequestException, HTTPError, OSError, ParseError, ValueError) as error:
            entry['error_type'] = type(error).__name__
    return result


def run():
    with ThreadPoolExecutor(max_workers=2) as workers:
        files = list(workers.map(fetch, PATHS))
    result = dict(status='metadata_audited', accession=DATASET, dataset_license='CC0-1.0',
                  source_task=TASK, source_inventory_sha256=INVENTORY_PIN, prefixes=files,
                  full_spectra_exported=False, competition_submission=False,
                  policy='Read only the first 1 MiB of each exact author mzML. Do not use putative or clinical-sample labels.')
    (Path('/kaggle/working') / RESULT).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


def build(out):
    earlier = json.loads((REFS / INVENTORY).read_bytes())
    source = earlier['result']['sources']['acyl_amide']
    if (earlier['aggregate_sha256'] != INVENTORY_PIN or earlier['status'] != 'VERIFIED_SOURCE_INVENTORY'
            or source['accession'] != DATASET or source['summary_cc0'] is not True
            or tuple(source['browser_candidate_examples']) != PATHS):
        raise ValueError('Expected the exact source inventory and two CC0 author standard mixtures')
    imports = ('from collections import Counter\nfrom concurrent.futures import ThreadPoolExecutor\n'
               'from hashlib import sha256\nimport json\nfrom pathlib import Path\nimport requests\n'
               'from urllib.parse import quote,urlparse\nfrom urllib3.exceptions import HTTPError\n'
               'from xml.etree.ElementTree import XMLPullParser,ParseError')
    names = ('DATASET', 'TASK', 'PATHS', 'MAX_BYTES', 'INVENTORY_PIN', 'RESULT')
    code = '\n\n'.join((imports, '\n'.join(f'{name}={globals()[name]!r}' for name in names),
                         *map(getsource, (scan_metadata, fetch, run)), 'run()')) + '\n'
    compile(code, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_internet=True, enable_gpu=False, dataset_sources=[], kernel_sources=[],
                    competition_sources=[])
    result = write_package(out, metadata, code.encode(), dict(observer_output=RESULT, metadata_only=True))
    result['internet'] = metadata['enable_internet']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
