"""Compose the 0.531 sanpier control with the public E1 spectrum-score exports."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path


CONTROL_C2 = 'd89dd2323e1c1b3efe2259c8df3b8b3a8a49fb753655a872983976f652afb6b6'
E1_HELPERS = 'da531d8d1bd856b8898577ba39a20bdc5c12b1aed52044faee437e157c9b0cf2'
EXPORT_CELLS = (
    (7, 6, 'f80acc5e6c0f1778b18ae8402f92c2a99681701910cfcdd168111dc332610cf1',
     '226fb5a7480730d312ded2ebbb0a11f85f677fd1ffc3edbc440d001d45ecaa8e'),
    (8, 7, '844a2f8384139e2328ffe9281af4f253ab653b1b24fc9765a381422e3ba755a6',
     'c8a77f1ffe1abacb19f731214ba3215f52024e31325981c861fcd9a8f21cf2b0'),
    (10, 9, '3ddbda3b3b1b1c65315de5de9a5c58dacf0ee5774e3a062f1342cba788b2eea9',
     '81f7131deb724330e6c8cb004f24f47983152009400a6b932633ea78de2ab9de'),
)


def _source(cells, index, expected_sha):
    source = ''.join(cells[index]['source'])
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != expected_sha:
        raise ValueError(f'Notebook cell {index} must match the pinned source. Got {digest}')
    return source


def build(control: Path, e1: Path, out: Path, owner: str, slug: str, fragment_guard: bool = False):
    metadata = json.loads((control / 'kernel-metadata.json').read_text())
    notebook = json.loads((control / metadata['code_file']).read_text())
    cells = notebook['cells']
    e1_cells = json.loads(e1.read_text())['cells']
    _source(cells, 41, CONTROL_C2)
    for control_index, e1_index, control_sha, e1_sha in EXPORT_CELLS:
        _source(cells, control_index, control_sha)
        cells[control_index]['source'] = _source(e1_cells, e1_index, e1_sha)

    e1_source = _source(e1_cells, 39, E1_HELPERS)
    helpers, _, original_entry = e1_source.rpartition('\nrun_e1(ROOT, COMP,')
    if not original_entry:
        raise ValueError('Could not isolate E1 score readers')
    # The source carries the scorer cache readers and adjudication used by SW/X7PPJ.
    # Its original terminal action is replaced by the paired-scan policy.
    here = Path(__file__).resolve().parent
    overlay = (here / 'paired_scan_overlay.py').read_text()
    setup = ''
    if fragment_guard:
        query_columns = "columns = ['molecule_id', 'spectrum_id', 'ionization_mode', 'adduct', 'collision_energy_ev']"
        if helpers.count(query_columns) != 1:
            raise ValueError('Expected one pinned E1 query projection')
        helpers = helpers.replace(query_columns, query_columns + " + ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']")
        fragment = base64.b64encode(zlib.compress((here / 'frag_phys_magma.py').read_bytes(), 9)).decode()
        setup = ('import base64, zlib, sys\nfrom pathlib import Path\n'
                 '_frag_dir = Path("/tmp/enveda_paired_fragment")\n_frag_dir.mkdir(exist_ok=True)\n'
                 f'(_frag_dir / "frag_phys_magma.py").write_bytes(zlib.decompress(base64.b64decode({fragment!r})))\n'
                 'sys.path.insert(0, str(_frag_dir))\n\n')
    entry = (setup + helpers + '\n\n' + overlay
             + f'\n\n_paired_scan_overlay(ROOT, COMP, IS_RERUN, _C2_E160_STATE, fragment_guard={fragment_guard!r})\n')
    compile(entry, '075_paired_scan', 'exec')
    cells.insert(42, dict(id='075-paired-scan', cell_type='code', source=entry, metadata={},
                          execution_count=None, outputs=[]))
    cells.insert(0, dict(id='075-paired-scan-sources', cell_type='markdown', metadata={}, source=(
        'Paired-acquisition experiment on the public sanpier 0.531 pipeline. Per-spectrum exports and alignment '
        'come from SW/X7PPJ E1. Source notebooks: '
        'https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap and '
        'https://www.kaggle.com/code/swx7ppj/casmi26-e1-multispectrum-adjudication-541.\n'
    )))
    metadata.update(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb', is_private=True, enable_internet=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, separators=(',', ':')))
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"Prepared {metadata['id']} in {out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--e1', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='qingyu1232')
    parser.add_argument('--slug')
    parser.add_argument('--fragment-guard', action='store_true')
    args = parser.parse_args()
    slug = args.slug or ('enveda-075-wave8-0531-paired-fragments' if args.fragment_guard else 'enveda-075-wave8-0531-paired-scans')
    build(args.control, args.e1, args.out, args.owner, slug, args.fragment_guard)
