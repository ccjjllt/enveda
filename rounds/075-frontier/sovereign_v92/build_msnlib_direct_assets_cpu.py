"""Stage the official MSnLib files that preserve single-acquisition metadata."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from build_e217_paired_scan_cpu import pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave80-msnlib-direct-assets'
SOURCE = Path(__file__).resolve().parents[1] / 'library_support/msnlib_catalog_coverage.py'
RUNNER = r'''
out = Path('/kaggle/working')
start = monotonic()
assets = {}
for name, expected in MS2_PINS.items():
    assets[name] = download(out / name, expected)
    print('[msnlib-direct-assets]', name, assets[name]['bytes'], assets[name]['sha256'], flush=True)
report = dict(status='MATERIALIZED', competition_inputs=False, competition_submission=False,
              record=RECORD, license='CC-BY-4.0', files=assets, elapsed_s=round(monotonic()-start,3))
(out / 'msnlib_direct_assets.json').write_text(json.dumps(report,indent=2)+'\n')
'''


def build(out):
    release = run_path(str(SOURCE))
    files = release['MS2_PINS']
    if len(files) != 18 or {len([name for name in files if name.endswith(f'_{ion}_ms2.mgf')])
                           for ion in ('pos','neg')} != {9}:
        raise ValueError('Expected the nine published library files per polarity')
    header = '\n'.join(f'{key} = {release[key]!r}' for key in ('RECORD','ORIGIN','MS2_PINS'))
    preamble = """import json
from hashlib import md5, sha256
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
"""
    code = '\n'.join((header,preamble,pick_functions(SOURCE.read_text(),('download',)),RUNNER))
    compile(code,SLUG,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}',title=SLUG,code_file='run.py',language='python',
                    kernel_type='script',is_private=True,enable_gpu=False,enable_internet=True,
                    enable_tpu=False,docker_image=CPU_IMAGE,dataset_sources=[],kernel_sources=[],competition_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata['id'],len(code),out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
