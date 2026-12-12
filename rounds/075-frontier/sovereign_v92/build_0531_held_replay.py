"""Route Sanpier v1 through a pinned anonymous input and seal its stage predictions."""

import argparse
import ast
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path
import re

from build_0531_held_input import SLUG as BRIDGE


SLUG = 'enveda-075-wave151-0531-held-replay'
EXTERNAL_SLUG = 'enveda-075-wave157-0531-external-replay'
EXTERNAL_BRIDGE = 'enveda-075-wave156-mass-spectra-held-external'
SOURCE_SHA = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
STAGES = {10: 'physical', 13: 'mass_prior', 16: 'dual_sync', 17: 'apex', 24: 'before_analog',
          34: 'vt_analog', 38: 'before_c2', 39: 'c2'}


def source(book, index):
    return ''.join(book['cells'][index]['source'])


def set_source(book, index, code):
    compile(code, f'{SLUG}:{index}', 'exec')
    book['cells'][index]['source'] = code


def replace(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f'Expected one occurrence of {before[:90]!r}')
    return code.replace(before, after, 1)


def unpack(code):
    encoded, = (n.args[0].value for n in ast.walk(ast.parse(code))
                if isinstance(n, ast.Call) and getattr(n.func, 'attr', None) == 'b85decode')
    return encoded, lzma.decompress(base64.b85decode(encoded))


def wrapped(code, edit):
    encoded, raw = unpack(code)
    updated = edit(raw.decode())
    compile(updated, 'held_replay_wrapped', 'exec')
    new = updated.encode()
    code = replace(code, encoded, base64.b85encode(lzma.compress(new)).decode())
    return replace(code, sha256(raw).hexdigest(), sha256(new).hexdigest())


def inner_notebook(book):
    _, original_pack = unpack(source(book, 6))
    packed = original_pack.decode()
    pins = {}
    for node in ast.parse(packed).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('FROZEN_B64', 'FROZEN_SHA256'):
                pins[name] = ast.literal_eval(node.value)
    original = base64.b64decode(pins['FROZEN_B64'])
    assert sha256(original).hexdigest() == pins['FROZEN_SHA256']
    inner = json.loads(original)

    def edit(index, before, after):
        set_source(inner, index, replace(source(inner, index), before, after))

    edit(4, 'DATA = locate_data_dir()', "import os\nDATA = Path(os.environ['ENVEDA_HELD_COMP'])")
    edit(26, "COMP = os.path.dirname(find('test.parquet'))", "COMP = os.environ['ENVEDA_HELD_COMP']")
    edit(28, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
         "assert comp == os.path.realpath(os.environ['ENVEDA_HELD_COMP'])")

    edit(36, '        row = 0\n        for batch in pf.iter_batches(batch_size=128):', '''
        sys.path.insert(0, str(Path.cwd()))
        import _held_reference_mask as held
        blocked_scorer = set(json.loads((held.PANEL / 'blocked_scorer.json').read_text()))
        masked_rows = 0
        before_mask_keys = set()
        row = 0
        for batch in pf.iter_batches(batch_size=128):''')
    line = "                extra_meta.append(d); extra_mz.append(x); extra_it.append(y); used_keys.add(r['scorer_key'])"
    edit(36, line, '''
                key = r['scorer_key']
                before_mask_keys.add(key)
                if (key in blocked_scorer or held.digest(key) in held.KEYS
                        or held.blocked_source(r['record_id']) or held.blocked_source(r['source'])
                        or held.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):
                    masked_rows += 1
                    continue
''' + line)
    edit(36, "len(extra_meta) == pins['added_rows'] and len(used_keys) == pins['added_keys']",
         "len(extra_meta) + masked_rows == pins['added_rows'] and len(before_mask_keys) == pins['added_keys']")
    edit(36, "        check(len(extra_meta) > 0, 'no eligible external references')",
         "        if not extra_meta:\n            return dict(path=None, added=0, keys=0, base_rows=n, masked_rows=masked_rows, error=None)")
    edit(36, "added=len(extra_meta), keys=len(used_keys), base_rows=n, error=None)",
         "added=len(extra_meta), keys=len(used_keys), base_rows=n, masked_rows=masked_rows, error=None)")
    line = "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)"
    edit(36, line, line + '''
assert _EXTERNAL_REFERENCE_STATE['error'] is None, _EXTERNAL_REFERENCE_STATE
Path('held_inner_reference.json').write_text(json.dumps(_EXTERNAL_REFERENCE_STATE))
''')
    for cell in inner['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    payload = json.dumps(inner, ensure_ascii=False, separators=(',', ':')).encode()
    packed = replace(packed, pins['FROZEN_B64'], base64.b64encode(lzma.compress(payload)).decode())
    packed = replace(packed, pins['FROZEN_SHA256'], sha256(payload).hexdigest())
    set_source(book, 6, wrapped(source(book, 6), lambda _: packed))
    set_source(book, 7, wrapped(source(book, 7), lambda body: replace(
        body, 'FROZEN.write_bytes(base64.b64decode(FROZEN_B64))',
        "import lzma\n    FROZEN.write_bytes(lzma.decompress(base64.b64decode(FROZEN_B64)))")))


def apex(code, exclude_massbank=False):
    code = replace(code, "  t0 = time.monotonic()\n  sub_path",
                   "  import _held_reference_mask as _held_ref\n  t0 = time.monotonic()\n  sub_path")
    code = replace(code, '  te = pd.read_parquet(test_paths[0])',
                   "  assert Path(test_paths[0]).resolve() == (COMP / 'test.parquet').resolve()\n"
                   "  te = pd.read_parquet(COMP / 'test.parquet')")
    code = replace(code, "      for idx, row in meta_df.iterrows():",
                   """      for idx, row in meta_df.iterrows():
        if any(_held_ref.blocked_source(row.get(col)) for col in ('source_library', 'record_id', 'spectrum_id', 'dataset')):
          continue""")
    code = replace(code, "'intensities', 'is_casmi_subset'],", "'intensities', 'is_casmi_subset', 'source_institution', 'authors', 'precursor_mz'],")
    code = replace(code, '      for row in mb_df.itertuples(index=False):',
                   """      for row in mb_df.itertuples(index=False):
        if _held_ref.blocked_source(row.source_institution) or _held_ref.blocked_source(row.authors):
          continue""")
    if exclude_massbank:
        code = replace(code, "  if mb_hits and 'massbank' in mb_hits[0].lower():",
                       "  if mb_hits and 'massbank' in mb_hits[0].lower() and not _held_ref.blocked_source('massbank'):")
    code = replace(code, "          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], '', smi))",
                   """          measured = prec if pd.isna(row.precursor_mz) else float(row.precursor_mz)
          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], '', smi, measured))""")
    code = replace(code, '  hits_count = 0',
                   "  checked = {}\n  hits_count = 0")
    code = replace(code, '          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])', '''
          if ri not in checked:
            measured = ref[8] if len(ref) > 8 else ref[1]
            try:
              checked[ri] = not (_held_ref.excluded_smiles(ref[7]) or _held_ref.copied_spectrum(measured, ref[4], ref[5]))
            except (ValueError, RuntimeError):
              checked[ri] = False
          if not checked[ri]:
            continue
          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])''')
    code = replace(code, '  use_cross_adduct =', '''
  if ext2_meta_hits and globals().get('ENABLE_EXTLIB2', False):
    raise ValueError('Unexpected third reference source, no source mask declared for it')
  use_cross_adduct =''')
    code = replace(code, '      mass_rejected=mass_rejected,', '''      mass_rejected=mass_rejected,
      held_window_references=len(checked),
      held_window_references_removed=sum(not allowed for allowed in checked.values()),''')
    for name in ('A', 'B'):
        code = replace(code, f"      print(f'[apex-extlib] Source {name} loading error: {{e}}')", '      raise')
    return code + "\nassert (ROOT / 'apex_extlib_audit.json').is_file(), 'Held APEX stage failed'\n"


def build(parent, bridge_receipt, bridge, out, external=False, owner=None):
    bridge_owner, slug, mount, counts = (
        ('qingyu1232', EXTERNAL_SLUG, EXTERNAL_BRIDGE, {'mb110': 110, 'pluskal64': 64}) if external
        else ('zhuating', SLUG, BRIDGE, {'e180121': 121, 'e18096': 96}))
    owner = owner or bridge_owner
    meta = json.loads((parent / 'kernel-metadata.json').read_bytes())
    raw = (parent / meta['code_file']).read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Expected the exact scored Sanpier v1 source')
    receipt_raw = bridge_receipt.read_bytes()
    receipt = json.loads(receipt_raw)
    files = {'test.parquet', 'sample_submission.csv', 'train.parquet', 'mask.json',
             'blocked_raw.json', 'blocked_scorer.json'}
    if (receipt['status'] != 'BLINDED_REFERENCE_INPUT' or receipt['cases_by_panel'] != counts
            or not re.fullmatch(rf'{bridge_owner}/{mount}/[1-9][0-9]*', bridge)
            or set(receipt['outputs']) != files or not receipt['counts']['retained']):
        raise ValueError('Expected a completed private E217 input bridge')
    receipt_sha = sha256(receipt_raw).hexdigest()
    book = json.loads(raw)
    ref = (Path(__file__).resolve().parents[1] / 'four_arm/baseline/reference_mask.py').read_text()
    ref = replace(ref, "PANEL = Path('/tmp/four_arm_comp')",
                  "import os\nPANEL = Path(os.environ['ENVEDA_HELD_COMP'])")
    new = f"""
_held_mount, = (p for p in INPUT.rglob('held_input_receipt.json') if {mount!r} in p.parts)
COMP = _held_mount.parent
_held_raw = _held_mount.read_bytes()
assert hashlib.sha256(_held_raw).hexdigest() == {receipt_sha!r}
_held_receipt = json.loads(_held_raw)
for _held_name, _held_sha in _held_receipt['outputs'].items():
    with (COMP / _held_name).open('rb') as _held_handle:
        assert hashlib.file_digest(_held_handle, 'sha256').hexdigest() == _held_sha, _held_name
os.environ['ENVEDA_HELD_COMP'] = str(COMP)
(ROOT / '_held_reference_mask.py').write_text({ref!r})
sys.path.insert(0, str(ROOT))
_held_stages = ROOT / 'held_stages'
_held_stages.mkdir()

def _held_capture(name):
    _src = ROOT / 'submission.csv'
    assert _src.is_file() and _src.stat().st_size
    shutil.copyfile(_src, _held_stages / (name + '.csv'))
"""
    def setup(body):
        begin = body.index('COMP = next(')
        end = body.index("if (COMP / 'test.parquet').is_file():")
        return body[:begin] + new + body[end:]

    set_source(book, 2, wrapped(source(book, 2), setup))
    inner_notebook(book)
    set_source(book, 17, wrapped(source(book, 17), lambda body: apex(body, exclude_massbank=external)))
    for index, name in STAGES.items():
        set_source(book, index, source(book, index) + f'\n_held_capture({name!r})\n')
    set_source(book, 40, source(book, 40) + f"""
_first_stage = ROOT / 'submission_baseline0465.csv'
assert _first_stage.is_file()
shutil.copyfile(_first_stage, _held_stages / 'inner.csv')
_stage_hashes = {{}}
for _held_stage in sorted(_held_stages.glob('*.csv')):
    _held_frame = pd.read_csv(_held_stage, dtype=str, keep_default_na=False)
    assert _held_frame.molecule_id.tolist() == SAMPLE_IDS, _held_stage
    assert _held_frame.smiles.str.split(';').map(len).between(1, 25).all()
    _stage_hashes[_held_stage.stem] = hashlib.sha256(_held_stage.read_bytes()).hexdigest()
assert len(_stage_hashes) == {len(STAGES) + 1} and IS_RERUN
assert _stage_hashes['c2'] == _v66ag_artifact['sha256']
_state_path = ROOT / 'held_inner_reference.json'
_held_final = dict(status='BLINDED_STAGE_PREDICTIONS', label_rows=0, rows=len(SAMPLE_IDS), source={SOURCE_SHA!r},
                   input_kernel={bridge!r}, input_manifest_sha256={receipt_sha!r},
                   input_files=_held_receipt['outputs'], stage_sha256=_stage_hashes,
                   inner_reference=json.loads(_state_path.read_bytes()))
(ROOT / 'held_replay_receipt.json').write_text(json.dumps(_held_final, indent=2) + '\\n')
print(_held_final)
""")
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    payload = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    assert len(payload) < 1_000_000
    meta.pop('id_no')
    meta.update(id=owner + '/' + slug, title=slug, code_file='run.ipynb', is_private=True,
                competition_sources=[], kernel_sources=[*meta['kernel_sources'], bridge])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(payload)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(payload).hexdigest(), len(payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('parent', 'bridge-receipt', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--bridge', required=True)
    parser.add_argument('--external', action='store_true')
    parser.add_argument('--owner', choices=('zhuating', 'qingyu1232'))
    build(**vars(parser.parse_args()))
