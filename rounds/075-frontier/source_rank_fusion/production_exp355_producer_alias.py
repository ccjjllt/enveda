"""Package an Exp355 visible replay using only the attributable v80 VT copy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-exp355-producer-vt'
PROBE_SLUG = 'enveda-075-exp355-producer-full-smoke'
AUTHOR = 'adityaraj0612/casmi26-exp355-0511-icegl-only/1'
AUTHOR_SHA = '9326d69adc78f1693b1581c0e99a4a2d050fb21d5cd5de971b82afc975137e77'
PRODUCER = 'popwenman/casmi26-scorer-train-v80/1'
PRODUCER_FILE = 'casmi_spectrum_model_ours_v80/final_model.pt'
REMOVED = 'bgunshui/casmi26-scorer-v2-model'
UNVERSIONED_MODEL = 'casmi26-scorer-v2-model/**/final_model.pt'
OUTPUT_SHA = '1d16f32eaa02c89e02ca301afe8a7346a94ddd57a12d3d485887128f8bd1fb3c'
CELL_INDEX = 27


def provenance():
    exact = json.loads((REFS / '075-public-exp355-exact-visible-run-2026-12-01.json').read_bytes())
    base = json.loads((REFS / '075-v80-archived-pooled-head-production-live-2026-11-30.json').read_bytes())
    producer_audit = json.loads((REFS / '075-scorer-v80-repack-audit-audit-2026-11-30.json').read_bytes())
    public = json.loads((REFS / '075-public-exp355-score-binding-2026-12-01.json').read_bytes())
    evidence = exact['scorer_v2_provenance']
    mirror = evidence['byte_identical_public_training_notebook']
    expected = {'bytes': evidence['checkpoint_bytes'], 'sha256': evidence['checkpoint_sha256']}
    if (exact['status'] != 'complete' or exact['source_sha256'] != AUTHOR_SHA
            or exact['independent_readback']['csv_sha256'] != OUTPUT_SHA
            or mirror['ref'] != PRODUCER or mirror['output'] != PRODUCER_FILE
            or mirror['audit_external_sources'] != 0 or mirror['already_used_vt_weight'] != .15
            or evidence['ref'] != REMOVED + '/1' or evidence['shared_vt_weight'] != .125
            or producer_audit['result']['original_ref'] != PRODUCER
            or producer_audit['result']['original'][PRODUCER_FILE] != expected
            or base['kernel_sources'] != [PRODUCER] or base['kaggle_status'] != 'COMPLETE'):
        raise ValueError('The two VT terms must share the independently verified producer checkpoint bytes')
    physical = public['license_and_eligibility']['massspecgym_forward_models']['datasets']
    mounted = exact['configuration']['dataset_sources']
    pinned = {ref.rsplit('/', 1)[0]: ref for ref in (*base['dataset_sources'], *physical)}
    if len(mounted) != 17 or set(mounted) != pinned.keys() or mounted.count(REMOVED) != 1:
        raise ValueError('The baseline and physical versions must cover the complete 17-source declaration')
    return exact, [pinned[ref] for ref in mounted if ref != REMOVED], expected


def build(out, source, metadata, probe_smoke=False):
    exact, datasets, checkpoint = provenance()
    declared = exact['configuration']
    author_metadata = json.loads(metadata.read_bytes())
    for name in ('dataset_sources', 'kernel_sources', 'competition_sources', 'docker_image', 'machine_shape'):
        if author_metadata[name] != declared[name]:
            raise ValueError(f'Changed original Exp355 mount or runtime declaration: {name}')
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != AUTHOR_SHA or author_metadata['id'] != AUTHOR.rsplit('/', 1)[0]:
        raise ValueError('Expected the exact published Exp355 v1 notebook')
    book = json.loads(raw)
    cells = book['cells']
    if sum(cell['cell_type'] == 'code' for cell in cells) != 26:
        raise ValueError('Unexpected Exp355 executable cell sequence')
    setup = ''.join(cells[10]['source'])
    if ("_own = [h for h in _hits if 'scorer-train-v80' in str(h)]" not in setup
            or "_hits = _own or [h for h in _hits if 'casmi-scorer-x1full' not in str(h) and 'casmi26-scorer-v2-model' not in str(h)]" not in setup):
        raise ValueError('The primary scorer discovery must already prefer the original producer')
    vt = ''.join(cells[CELL_INDEX]['source'])
    prior = f"['{UNVERSIONED_MODEL}', 0.125]"
    last = "[os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]"
    if (vt.count(prior) != 1 or vt.count(last) != 1 or vt.index(prior) >= vt.index(last)
            or vt.count('VT_CFG = ') != 1 or "['casmi-scorer-x1full/**/final_model.pt', 0.375]" not in vt):
        raise ValueError('Original ordered virtual-tier scorer terms differ')
    guard = (
        "from hashlib import file_digest as _vt_producer_file_digest\n"
        "from pathlib import Path as _vt_producer_path\n"
        "_vt_producer_copy = _vt_producer_path(OURS_BUNDLE) / 'final_model.pt'\n"
        "with _vt_producer_copy.open('rb') as _vt_producer_stream:\n"
        "    _vt_producer_sha = _vt_producer_file_digest(_vt_producer_stream, 'sha256').hexdigest()\n"
        f"if (_vt_producer_copy.stat().st_size, _vt_producer_sha) != ({checkpoint['bytes']!r}, {checkpoint['sha256']!r}):\n"
        "    raise ValueError('Unexpected attributable VT producer checkpoint')\n"
        "print('[vt] verified producer checkpoint SHA256', _vt_producer_sha, flush=True)\n"
    )
    patched = vt.replace('VT_CFG = ', guard + 'VT_CFG = ', 1).replace(prior, '[str(_vt_producer_copy), 0.125]', 1)
    cells[CELL_INDEX]['source'] = patched.splitlines(keepends=True)
    changed = [CELL_INDEX]
    if probe_smoke:
        mode = ''.join(cells[3]['source'])
        fast = "COMMIT_MODE = 'fast'"
        if mode.count(fast) != 1:
            raise ValueError('Expected the author commit-mode switch exactly once')
        cells[3]['source'] = mode.replace(fast, "COMMIT_MODE = 'smoke'", 1).splitlines(keepends=True)
        changed.insert(0, 3)
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{AUTHOR}:{index}', 'exec')
    payload = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(payload) >= 1_000_000:
        raise ValueError('Notebook exceeds the Kaggle source size limit')
    slug = PROBE_SLUG if probe_smoke else SLUG
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='experiment.ipynb', language='python',
                kernel_type='notebook', is_private=True, enable_gpu=True, enable_internet=False,
                competition_sources=declared['competition_sources'], dataset_sources=datasets,
                kernel_sources=[PRODUCER], machine_shape=declared['machine_shape'], docker_image=declared['docker_image'])
    return write_package(out, meta, payload, dict(
        device='NvidiaTeslaT4', output='submission.csv', source_ref=AUTHOR, source_sha256=AUTHOR_SHA,
        expected_visible_csv_sha256=None if probe_smoke else OUTPUT_SHA, producer_ref=PRODUCER, producer_output=PRODUCER_FILE,
        producer_checkpoint=checkpoint, removed_dataset=REMOVED + '/1', preserved_vt_weights=[.125, .375, .15],
        altered_cell_indices=changed, image=declared['docker_image'], dataset_sources=datasets,
        scope=('Author 12-row smoke on the visible commit input. Run the frozen inner scoring path '
               'to exercise compatible RDKit preseed and both physical forwards. ' if probe_smoke else 'Visible parity research. ')
              + 'Original archive declared dataset slugs without explicit versions. '
              'Use the 14 verified v80 base versions and two recorded Exp355 physical model versions.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--probe-smoke', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False))
