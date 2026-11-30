"""Package the v4 C34 reserve pass without changing the queued v4 notebook."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from production import definition
from production_npx import replace_once
from production_v80_c34_depth import ARCHIVE_CELL, V4_META_SHA, V4_SOURCE_SHA, archived_literal, patch_archive, serialize


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / 'virtual_np'
SLUG = 'enveda-075-v80-c34-depth-forward'


def compress_archive(cell):
    token, encoded = archived_literal(cell, 'FROZEN_B64')
    packed = base64.b64encode(zlib.compress(base64.b64decode(encoded, validate=True), level=9)).decode()
    original = 'FROZEN_B64 = ' + token
    compact = "import base64 as _frozen_base64, zlib as _frozen_zlib\n"
    compact += f'FROZEN_ZLIB_B64 = {packed!r}\n'
    compact += ('FROZEN_B64 = _frozen_base64.b64encode(_frozen_zlib.decompress('
                '_frozen_base64.b64decode(FROZEN_ZLIB_B64))).decode(\'ascii\')')
    cell = replace_once(cell, original, compact)
    compile(cell, f'{SLUG}:archive', 'exec')
    return cell


def stage_source():
    names = ('v80_depth_requests', 'v80_depth_apply', 'v80_depth_forward', 'v80_depth_assemble')
    modules = {name + '.py': (HERE / (name + '.py')).read_text() for name in names}
    modules['deep_c34_pareto.py'] = '\n\n'.join(definition(HERE / 'deep_c34_pareto.py', name)
                                              for name in ('dominates', 'decisions'))
    modules['v80_depth_primitives.py'] = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nimport json\n'
        'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula',
        definition(VIRTUAL / 'c39_request_cache.py', 'identity_function'),
        definition(VIRTUAL / 'final_native_top5.py', 'formula'),
        definition(VIRTUAL / 'build_final_native_outsider_mb110_depth50.py', 'spectral_array_bytes'),
    ))
    for filename, module in modules.items():
        compile(module, filename, 'exec')
    raw = json.dumps(modules, separators=(',', ':')).encode()
    encoded = base64.b64encode(zlib.compress(raw, level=9)).decode()
    digest = sha256(raw).hexdigest()
    cell = f"""import base64 as _depth_b64, json as _depth_json, sys as _depth_sys, zlib as _depth_zlib
from hashlib import sha256 as _depth_sha
from pathlib import Path as _depth_path
from tempfile import TemporaryDirectory as _depth_tmp
_depth_raw = _depth_zlib.decompress(_depth_b64.b64decode({encoded!r}))
if _depth_sha(_depth_raw).hexdigest() != {digest!r}:
    raise ValueError('The C34 reserve code archive differs')
with _depth_tmp(dir='/kaggle/working') as _depth_dir:
    for _depth_name, _depth_src in _depth_json.loads(_depth_raw).items():
        (_depth_path(_depth_dir) / _depth_name).write_text(_depth_src)
    _depth_sys.path.insert(0, _depth_dir)
    try:
        from v80_depth_assemble import depth_overlay
        depth_overlay(_depth_path('/kaggle/working'), NB_T0, _v4_guarded)
    finally:
        _depth_sys.path.remove(_depth_dir)
"""
    compile(cell, f'{SLUG}:depth', 'exec')
    return cell, digest


def build(base, out):
    raw = (base / 'experiment.ipynb').read_bytes()
    meta = (base / 'kernel-metadata.json').read_bytes()
    if sha256(raw).hexdigest() != V4_SOURCE_SHA or sha256(meta).hexdigest() != V4_META_SHA:
        raise ValueError('Use the exact v4 source currently accepted by Kaggle')
    book, metadata = json.loads(raw), json.loads(meta)
    anchor = book['cells'][ARCHIVE_CELL]
    patched, original_inner, patched_inner = patch_archive(''.join(anchor['source']))
    anchor['source'] = compress_archive(patched).splitlines(keepends=True)
    stage, code_pin = stage_source()
    book['cells'].append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                              source=stage.splitlines(keepends=True)))
    notebook = serialize(book)
    if len(notebook) >= 1_000_000:
        raise ValueError(f'The Kaggle notebook is over its byte limit: {len(notebook)}')
    metadata.update(id=f'jiyujia/{SLUG}', title=SLUG)
    metadata_raw = (json.dumps(metadata, indent=2) + '\n').encode()
    result = dict(status='packaged', notebook=metadata['id'], notebook_bytes=len(notebook),
                  notebook_sha256=sha256(notebook).hexdigest(), metadata_sha256=sha256(metadata_raw).hexdigest(),
                  original_v4_sha256=V4_SOURCE_SHA, original_inner_sha256=original_inner,
                  patched_inner_sha256=patched_inner, forward_code_sha256=code_pin,
                  changed_outer_cells=[ARCHIVE_CELL, len(book['cells']) - 1], changed_inner_cells=[34],
                  competition_submission=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_bytes(metadata_raw)
    (out / 'c34_depth_forward_candidate_seal.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
