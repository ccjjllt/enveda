"""Package source-masked full v80 replays of the blinded MultiMS2 H/Na panel."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import pc_guard_riken_stage as stage
import production_v80_c34_adduct_split as c34
import production_v80_parent_multirebuilt as serial
import production_v80_parent_multirebuilt_parallel as parallel
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from production_v80_c34_depth import archived_literal


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
BRIDGE = 'enveda-075-multims2-v80-acquisition-bridge'
RELAY = 'enveda-075-multims2-v80-acquisition-relay'
SLUG = 'enveda-075-multims2-v80-c34-terminal'
REPORT = 'multims2_v80_c34_terminal_seal.json'
RECIPES = ('stock', 'proton_only', 'split')
MASK = ('multims2', 'zamboni', 'msv000099369', 'nist')


def checked_bridge(path, pin):
    raw = path.read_bytes()
    seal = json.loads(raw)
    if (sha256(raw).hexdigest() != pin or seal['status'] != 'BRIDGED' or (seal['cases'], seal['scans']) != (32, 64)
            or seal['labels_exported'] or seal['wrong_spectra_exported'] or seal['competition_submission']
            or seal['competition_test_read'] or seal['source_holdout'] != list(MASK)
            or set(seal['input_fields']) != stage.INPUT_COLUMNS or set(seal['output_sha256']) != stage.INPUT_FILES):
        raise ValueError('Require verified bytes for the exact blind bridge or its byte-identical relay')
    return seal


def build_relay(out, bridge_seal, bridge_pin, owner):
    seal = checked_bridge(bridge_seal, bridge_pin)
    pins = {**seal['output_sha256'], 'acquisition_bridge_seal.json': bridge_pin}
    blobs = {}
    for name, pin in pins.items():
        raw = (bridge_seal if name == 'acquisition_bridge_seal.json' else bridge_seal.with_name(name)).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f'The anonymous relay source differs: {name}')
        blobs[name] = base64.b64encode(raw).decode()
    runtime = f"""from base64 import b64decode
from hashlib import sha256
from pathlib import Path
root = Path('/kaggle/working')
pins = {pins!r}
for name, encoded in {blobs!r}.items():
    raw = b64decode(encoded, validate=True)
    if sha256(raw).hexdigest() != pins[name]:
        raise ValueError(f'Anonymous relay bytes differ: {{name}}')
    (root / name).write_bytes(raw)
print('Verified three anonymous acquisition files', flush=True)
"""
    compile(runtime, RELAY, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    metadata = dict(id=f'{owner}/{RELAY}', title=RELAY, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[], dataset_sources=[], docker_image=image)
    return write_package(out, metadata, runtime.encode(), dict(bridge_sha256=bridge_pin, device='CPU',
                         output_sha256=pins, labels_mounted=False, cases=32, spectra=64))


def query_mount(masks, bootstrap, bridge, pin, seal):
    with TemporaryDirectory(prefix='multims2-c34-boot-') as temp:
        root = Path(temp)
        for name in stage.INPUT_FILES:
            (root / name).touch()
        holdout = root / 'holdout.json'
        holdout.write_text(json.dumps(dict(blocked_keys=[], blocked_scaffolds=[], blocked_sources=MASK)))
        filter_code = (HERE / 'pc_guard_riken_references.source').read_text()
        filter_code = replace_once(filter_code, "if not stats['retained'] or not stats['source_removed']:",
                                   "if not stats['retained']:")
        body = masks.prepare_source(root, holdout, bootstrap, filter_code)
    assignment = masks.assignment(body, '_four_blobs')
    blobs = ast.literal_eval(assignment.value)
    body = replace_once(body, ast.get_source_segment(body, assignment),
                        f'_four_blobs = { {name: item for name, item in blobs.items() if name not in stage.INPUT_FILES}!r}')
    source_slug = bridge.split('/')[1]
    mount = f"""
_multi_seal, = (p for p in INPUT.rglob('acquisition_bridge_seal.json') if {source_slug!r} in p.parts)
_multi_raw = _multi_seal.read_bytes()
if hashlib.sha256(_multi_raw).hexdigest() != {pin!r} or json.loads(_multi_raw) != {seal!r}:
    raise ValueError('MultiMS2 bridge seal differs from the verified exact corpus')
for _name, _pin in json.loads(_multi_raw)['output_sha256'].items():
    _bytes = _multi_seal.with_name(_name).read_bytes()
    if hashlib.sha256(_bytes).hexdigest() != _pin:
        raise ValueError('MultiMS2 acquisition bytes differ: ' + _name)
    (_four_root / _name).write_bytes(_bytes)
_multi_test = pd.read_parquet(_four_root / 'test.parquet')
_multi_sample = pd.read_csv(_four_root / 'sample_submission.csv', dtype=str, keep_default_na=False)
_multi_ids = _multi_sample.molecule_id.tolist()
if (set(_multi_test.columns) != set({sorted(stage.INPUT_COLUMNS)!r}) or len(_multi_test) != 64
        or len(_multi_ids) != 32 or _multi_ids != sorted(set(_multi_ids))
        or set(_multi_test.molecule_id) != set(_multi_ids) or not _multi_sample.smiles.eq('CCO').all()
        or not _multi_test.spectrum_id.is_unique or set(_multi_test.instrument_type) != {{'QTOF'}}
        or set(_multi_test.ionization_mode) != {{'positive'}}
        or any(len(group) != 2 or set(group.adduct) != {{'[M+H]+', '[M+Na]+'}}
               for _, group in _multi_test.groupby('molecule_id'))
        or any(len(ce) != 1 or ce[0] not in (20., 40., 60.) for ce in _multi_test.collision_energy_ev)):
    raise ValueError('Expected the fixed anonymous QTOF H/Na cohort')
del _multi_test, _multi_sample
(ROOT / 'acquisition_bridge_seal.json').write_bytes(_multi_raw)
os.environ['CASMI_TEST_PATH'] = str(_four_root / 'test.parquet')
os.environ['CASMI_SAMPLE_PATH'] = str(_four_root / 'sample_submission.csv')
"""
    anchor = "_four_raw, = {p.resolve() for p in Path('/kaggle/input').rglob('train.parquet')"
    return replace_once(body, anchor, mount + '\n' + anchor)


def replace_block(source, start, end, replacement):
    first = source.index(start)
    last = source.index(end, first + len(start))
    return replace_once(source, source[first:last], replacement)


def mask_apex(source):
    source = replace_block(source, '  test_paths = sorted(', '  from rdkit import Chem, RDLogger',
                           "  assert not globals().get('ENABLE_EXTLIB2', False)\n"
                           "  te = pd.read_parquet(COMP / 'test.parquet')\n\n")
    source = replace_once(source, '  refs = []\n',
                          "  refs = []\n  _multi_apex_audit = dict(A_source=0, B_source=0, A_copy=0, B_copy=0, A_kept=0, B_kept=0)\n")
    source = replace_once(source, '      for idx, row in meta_df.iterrows():\n', '''      for idx, row in meta_df.iterrows():
        if not _four_mask.reference_origin_allowed(*(row.get(name) for name in
               ('source_library', 'library', 'source', 'record_id', 'spectrum_id', 'dataset', 'authors'))):
          _multi_apex_audit['A_source'] += 1
          continue
''')
    source = replace_once(source, "columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']",
                          "columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', "
                          "'source_institution', 'authors', 'precursor_mz']")
    source = replace_once(source, '      for row in mb_df.itertuples(index=False):\n', '''      for row in mb_df.itertuples(index=False):
        if not _four_mask.reference_origin_allowed(row.source_institution, row.authors):
          _multi_apex_audit['B_source'] += 1
          continue
''')
    marker_a = '          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))'
    # Source C uses the same append statement but is disabled in this exact notebook.
    a_prefix, c_suffix = source.split('  # Source C:', 1)
    a_prefix = replace_once(a_prefix, marker_a, '''          if _four_mask.copied_spectrum(prec, mz_p, it_p):
            _multi_apex_audit['A_copy'] += 1
            continue
          _multi_apex_audit['A_kept'] += 1
''' + marker_a)
    source = a_prefix + '  # Source C:' + c_suffix
    marker_b = "          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], '', smi))"
    source = replace_once(source, marker_b, '''          ref_prec = float(row.precursor_mz) if pd.notna(row.precursor_mz) else prec
          if _four_mask.copied_spectrum(ref_prec, mz_p, it_p):
            _multi_apex_audit['B_copy'] += 1
            continue
          _multi_apex_audit['B_kept'] += 1
''' + marker_b)
    return replace_once(source, '  if not refs:\n',
                        "  _multi_apex_audit['retained'] = len(refs)\n"
                        "  (ROOT / 'multims2_v80_apex_mask.json').write_text(json.dumps(_multi_apex_audit, sort_keys=True))\n"
                        '  if not refs:\n')


def instrument_shared_c34(source):
    marker, runner = archived_literal(source, 'RUNNER')
    runner = replace_once(runner, '    tasks, extra = [], {}\n', '    tasks, extra = [], {}\n'
                          '    counts = dict(attempted=0, scored=0, paired_attempted=0, paired_scored=0)\n')
    runner = replace_once(runner, '        spectra = spectra[:16]\n', '''        spectra = spectra[:16]
        paired = all(scan['mode'] == 1 for scan in spectra) and {scan['adduct'] for scan in spectra} == {'[M+H]+', '[M+Na]+'}
        counts['attempted'] += 1
        counts['paired_attempted'] += paired
''')
    runner = replace_once(runner, '        tol = target * 10e-6\n', "        counts['scored'] += 1\n"
                          "        counts['paired_scored'] += paired\n        tol = target * 10e-6\n")
    runner = replace_once(runner, "    json.dump(res, open(OUT, 'w'))\n", "    json.dump(res, open(OUT, 'w'))\n"
                          "    counts['candidate_lists'] = len(res)\n"
                          "    counts['nonempty_candidate_lists'] = sum(bool(row['pc']) for row in res.values())\n"
                          "    with open(os.path.join(os.path.dirname(OUT), 'multims2_v80_c34_counts.json'), 'w') as report:\n"
                          '        json.dump(counts, report, sort_keys=True)\n')
    compile(runner, 'multims2-v80-c34-counts', 'exec')
    return replace_once(source, marker, repr(runner))


def apply_c34_recipe(source, recipe):
    if recipe == 'stock':
        return source
    if recipe == 'split':
        marker, core = archived_literal(source, 'CORE')
        return replace_once(source, marker, repr(c34.patch_core(core, proton_sodium_only=True)))
    marker, runner = archived_literal(source, 'RUNNER')
    # Authentic dual-ion median target and reference windows are calculated before this change.
    runner = replace_once(runner, '            z = pc.molecule_logits(bank, spectra)',
                          "            views = [s for s in spectra if s['adduct'] == '[M+H]+'] if paired else spectra\n"
                          '            z = pc.molecule_logits(bank, views)')
    compile(runner, 'multims2-v80-c34-proton-only', 'exec')
    return replace_once(source, marker, repr(runner))


def terminal_seal(recipe, bridge, pin):
    return f"""
import json, hashlib
from pathlib import Path
import pandas as pd
_multi_root = Path('/kaggle/working')
_multi_files = ('submission.csv', 'submission_before_vt.csv', 'pc_lists.json', 'multims2_v80_c34_counts.json',
                'acquisition_bridge_seal.json', 'four_reference_audit.json', 'four_inner_reference.json',
                'multims2_v80_apex_mask.json',
                'vt_parent_multirebuilt.json', 'execution_receipt.json', 'v43_execution_receipt.json')
_multi_outputs = {{name: hashlib.sha256((_multi_root / name).read_bytes()).hexdigest()
                   for name in _multi_files if (_multi_root / name).is_file()}}
_multi_brief = {{}}
for _name in ('submission.csv', 'submission_before_vt.csv'):
    if _name not in _multi_outputs:
        continue
    _result = pd.read_csv(_multi_root / _name, dtype=str, keep_default_na=False)
    if (list(_result.columns) != ['molecule_id', 'smiles'] or _result.molecule_id.tolist() != _multi_ids
            or not _result.smiles.map(lambda x: 1 <= len(x.split(';')) <= 25 and all(x.split(';'))).all()):
        raise ValueError('Full terminal acquisition roster differs')
    _multi_brief[_name] = len(_result)
_counts = (json.loads((_multi_root / 'multims2_v80_c34_counts.json').read_text())
           if 'multims2_v80_c34_counts.json' in _multi_outputs else None)
_inner = (json.loads((_multi_root / 'v43_execution_receipt.json').read_text())
          if 'v43_execution_receipt.json' in _multi_outputs else {{}})
_missing = sorted(set(_multi_files) - _multi_outputs.keys())
_valid_inner = (_inner.get('processed_molecules') == 32 and _inner.get('placeholder_rows') == 0
                and _inner.get('main_errors') == 0 and _inner.get('scoring_rerun') is True)
_valid_c34 = bool(_counts and _counts['attempted'] == _counts['paired_attempted'] == 32
                  and _counts['scored'] == _counts['paired_scored'] == 32)
_seal = dict(status='complete_terminal' if not _missing and _valid_inner and _valid_c34 else 'partial_terminal',
             recipe={recipe!r},
             bridge_ref={bridge!r}, bridge_sha256={pin!r}, observed_hashes=_multi_outputs,
             missing=_missing, rows=_multi_brief, c34_counts=_counts, blocked_sources={list(MASK)!r},
             cases=32, spectra=64, processed_molecules=_inner.get('processed_molecules'),
             placeholder_rows=_inner.get('placeholder_rows'), main_errors=_inner.get('main_errors'), scoring_path=IS_RERUN,
             competition_submission=False, official_test_read=False, labels_mounted=False)
(_multi_root / {REPORT!r}).write_text(json.dumps(_seal, indent=2, allow_nan=False) + '\\n')
print('MULTIMS2_V80_C34_TERMINAL', json.dumps(_seal, sort_keys=True), flush=True)
"""


def prepare_book(book, bridge, pin, seal, recipe):
    helpers = run_path(str(HERE.parent / 'final_native_top5_production/build_koushik.py'))
    masks = helpers['masks']
    source_audit = json.loads((REFS / c34.SOURCE_RECEIPT).read_bytes())
    inner_pin, encoded = (archived_literal(masks.cell(book, 5), name)[1] for name in ('FROZEN_SHA256', 'FROZEN_B64'))
    if (inner_pin != source_audit['frozen_inner_notebook_sha256']
            or sha256(base64.b64decode(encoded, validate=True)).hexdigest() != inner_pin):
        raise ValueError('The original C34 notebook differs from the published source audit')

    def capture(inner):
        body = masks.cell(inner, 34)
        for key, expected in (('CORE', 'module_sha256'), ('RUNNER', 'runner_sha256')):
            if sha256(archived_literal(body, key)[1].encode()).hexdigest() != source_audit['sites']['c34'][expected]:
                raise ValueError('C34 source differs from the measured blind replay')
        masks.set_cell(inner, 34, apply_c34_recipe(instrument_shared_c34(body), recipe))
        body = replace_once(masks.cell(inner, 36), 'or reference_mask.copied_spectrum(prec, x, y)):',
                            "or reference_mask.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):")
        masks.set_cell(inner, 36, body)

    bootstrap = masks.route_engine(book, bundle_index=5, driver_index=6, patch_inner=capture, allow_empty_extension=True)
    setup = masks.cell(book, 1)
    setup = replace_block(setup, 'COMP = next(', "if (COMP / 'test.parquet').is_file():",
                          query_mount(masks, bootstrap, bridge, pin, seal))
    setup = replace_once(setup, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'", 'assert IS_RERUN\nRUN_PIPELINE = True')
    masks.set_cell(book, 1, setup)
    masks.set_cell(book, 13, replace_block(masks.cell(book, 13), '    tp = sorted(', '    sub = pd.read_csv(',
                                          "    te = pd.read_parquet(COMP / 'test.parquet')\n"))
    body = replace_block(masks.cell(book, 14), '        test_files = sorted(', '        if not test_files or',
                         "        test_files = [COMP / 'test.parquet']\n        train_files = [COMP / 'train.parquet']\n")
    masks.set_cell(book, 14, body)
    masks.set_cell(book, 15, replace_block(masks.cell(book, 15), '    tp = sorted(', '    if not tp:',
                                          "    tp = [str(COMP / 'test.parquet')]\n"))
    masks.set_cell(book, 16, mask_apex(masks.cell(book, 16)))
    body = replace_once(masks.cell(book, 19), "ap_train(_ap_locate(inp, 'train.parquet'), deadline=deadline)",
                        "ap_train(os.environ['PANEL_ORIGINAL_TRAIN'], deadline=deadline)")
    masks.set_cell(book, 19, body)
    body = replace_once(masks.cell(book, 21), "train = _npx_locate(inp, 'train.parquet')",
                        "train = os.environ['PANEL_ORIGINAL_TRAIN']")
    masks.set_cell(book, 21, body)
    body = masks.cell(book, 22)
    marker = '            train = sorted(Path(inp).rglob("train.parquet"),'
    masks.set_cell(book, 22, replace_block(body, marker, '\n            model, feats,',
                                          "            train = os.environ['PANEL_ORIGINAL_TRAIN']"))
    body = replace_block(masks.cell(book, 23), "            if 'COMP' in globals()",
                         '            audit.update(info)',
                         "            tier_a, tier_b, info = ex_sets(os.environ['PANEL_ORIGINAL_TRAIN'], inp, deadline)\n")
    masks.set_cell(book, 23, body)
    book['cells'].append(dict(id='multims2-v80-terminal-seal', cell_type='code', metadata={}, outputs=[],
                              execution_count=None, source=terminal_seal(recipe, bridge, pin).splitlines(keepends=True)))
    for i, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:cell{i}', 'exec')
            cell.update(outputs=[], execution_count=None)
    return book


def build(out, original, bridge, bridge_seal, bridge_pin, recipe, owner):
    if not re.fullmatch(rf'[a-z0-9]+/(?:{BRIDGE}|{RELAY})/[1-9][0-9]*', bridge):
        raise ValueError('Mount the exact version of the anonymous acquisition bridge or relay')
    seal = checked_bridge(bridge_seal, bridge_pin)
    verified = json.loads((REFS / c34.BASE_RECEIPT).read_bytes())
    with TemporaryDirectory(prefix='multims2-v80-rebuild-') as temp:
        serial_path, parallel_path = (Path(temp) / name for name in ('serial', 'parallel'))
        serial.build(original, 'qingyu1232', serial_path)
        rebuilt = parallel.package(serial_path, parallel_path, 'smoke', 'qingyu1232')
        if rebuilt['runtime_sha256'] != verified['runtime_sha256'] or rebuilt['metadata_sha256'] != verified['metadata_sha256']:
            raise ValueError('The rebuilt baseline differs from the verified 0.512 production candidate')
        metadata = json.loads((parallel_path / 'kernel-metadata.json').read_bytes())
        book = json.loads((parallel_path / 'experiment.ipynb').read_bytes())
    book = prepare_book(book, bridge, bridge_pin, seal, recipe)
    slug = f'{SLUG}-{recipe.replace("_", "-")}'
    metadata.update(id=f'{owner}/{slug}', title=slug, kernel_sources=[*metadata['kernel_sources'], bridge])
    packed = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(packed) >= 1_000_000:
        raise ValueError('The archival comparison exceeds Kaggle source size')
    return write_package(out, metadata, packed, dict(base_ref=verified['ref'], base_sha256=rebuilt['runtime_sha256'],
                         bridge_ref=bridge, bridge_sha256=bridge_pin, recipe=recipe, blocked_sources=list(MASK),
                         cases=32, spectra=64, device=metadata['machine_shape'], official_test_read=False,
                         outputs=[REPORT, 'submission.csv', 'submission_before_vt.csv', 'multims2_v80_c34_counts.json']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--original', type=Path)
    parser.add_argument('--bridge')
    parser.add_argument('--bridge-seal', type=Path, required=True)
    parser.add_argument('--bridge-pin', required=True)
    parser.add_argument('--recipe', choices=RECIPES)
    parser.add_argument('--relay', action='store_true')
    parser.add_argument('--owner', choices=('qingyu1232', 'zhuating', 'ccjjllt', 'jiyujia'), required=True)
    options = vars(parser.parse_args())
    if options.pop('relay'):
        for key in ('original', 'bridge', 'recipe'):
            if options.pop(key) is not None:
                parser.error(f'--{key} is only used for a terminal replay')
        receipt = build_relay(**options)
    else:
        if any(options[key] is None for key in ('original', 'bridge', 'recipe')):
            parser.error('Terminal replay requires --original, --bridge and --recipe')
        receipt = build(**options)
    print(json.dumps(receipt, allow_nan=False))
