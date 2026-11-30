"""Package the private RIKEN FT v80 archive and blinded PC guard comparison."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

from production import BASE_SHA, META_SHA, definition
from production_v80_guarded_npx import patch_apex


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken-pc-guard-v80-archive'
BRIDGE = 'enveda-075-riken-pc-guard-acquisition-bridge'
INPUT_COLUMNS = {'molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
                 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'instrument_type',
                 'collision_energy_orig', 'collision_energy_orig_units', 'base_peak_intensity'}
INPUT_FILES = {'test.parquet', 'sample_submission.csv'}


def read_bridge(path):
    receipt = json.loads(path.read_bytes())
    if receipt['status'] != 'BRIDGED' or not re.fullmatch(rf'jiyujia/{BRIDGE}/[1-9][0-9]*', receipt['kernel']):
        raise ValueError('A completed private acquisition bridge is required before packaging')
    seal_path = HERE.parents[2] / receipt['local_input'] / 'acquisition_bridge_seal.json'
    raw = seal_path.read_bytes()
    seal = json.loads(raw)
    if (sha256(raw).hexdigest() != receipt['seal_sha256'] or seal != receipt['seal']
            or seal['status'] != 'BRIDGED' or (seal['cases'], seal['scans']) != (80, 212)
            or seal['identity_audit_sha256'] != receipt['identity_audit_sha256']
            or set(seal['input_fields']) != INPUT_COLUMNS or set(seal['output_sha256']) != INPUT_FILES):
        raise ValueError('Unexpected frozen bridge seal or input schema')
    for filename, pin in seal['output_sha256'].items():
        if sha256(seal_path.with_name(filename).read_bytes()).hexdigest() != pin:
            raise ValueError(f'The frozen anonymous input differs: {filename}')
    return receipt['kernel'], receipt['seal_sha256'], seal


def mount_source(masks, bootstrap, bridge_pin, bridge_seal, *, bridge_slug=BRIDGE, blocked_sources=('riken', 'nist'),
                 expected_adduct='[M+H]+'):
    with TemporaryDirectory(prefix='riken-v80-archive-bootstrap-') as t:
        root = Path(t)
        for filename in INPUT_FILES:
            (root / filename).touch()
        holdout = root / 'holdout.json'
        holdout.write_text(json.dumps(dict(blocked_keys=[], blocked_scaffolds=[], blocked_sources=list(blocked_sources))))
        source = masks.prepare_source(root, holdout, bootstrap, (HERE / 'pc_guard_riken_references.source').read_text())
    assignment = masks.assignment(source, '_four_blobs')
    blobs = ast.literal_eval(assignment.value)
    if set(blobs) != INPUT_FILES | {'mask.json', 'four_reference_mask.py'}:
        raise ValueError('Unexpected historical masked input bundle')
    source = masks.rewrite(source, ast.get_source_segment(source, assignment),
                           f'_four_blobs = { {name: blobs[name] for name in blobs if name not in INPUT_FILES}!r}')
    anchor = "_four_raw, = {p.resolve() for p in Path('/kaggle/input').rglob('train.parquet')"
    mount = f"""
import csv
_pc_guard_seal, = (p for p in INPUT.rglob('acquisition_bridge_seal.json') if {bridge_slug!r} in p.parts)
_pc_guard_seal_raw = _pc_guard_seal.read_bytes()
if hashlib.sha256(_pc_guard_seal_raw).hexdigest() != {bridge_pin!r}:
    raise ValueError('The mounted acquisition bridge seal differs')
_pc_guard_bridge = json.loads(_pc_guard_seal_raw)
if _pc_guard_bridge != {bridge_seal!r}:
    raise ValueError('Incorrect acquisition bridge manifest')
for _name, _pin in _pc_guard_bridge['output_sha256'].items():
    _bytes = _pc_guard_seal.with_name(_name).read_bytes()
    if hashlib.sha256(_bytes).hexdigest() != _pin:
        raise ValueError('Incorrect blind input bytes: '+_name)
    (_four_root / _name).write_bytes(_bytes)
(ROOT / 'acquisition_bridge_seal.json').write_bytes(_pc_guard_seal_raw)
_pc_guard_test = pd.read_parquet(_four_root / 'test.parquet')
with (_four_root / 'sample_submission.csv').open(newline='') as _handle:
    _pc_guard_sample = list(csv.DictReader(_handle))
if (set(_pc_guard_test.columns) != set({sorted(INPUT_COLUMNS)!r})
        or len(_pc_guard_test) != _pc_guard_bridge['scans']
        or len(_pc_guard_sample) != _pc_guard_bridge['cases']
        or any(row['smiles'] != 'CCO' for row in _pc_guard_sample)
        or sorted(set(_pc_guard_test.molecule_id)) != [row['molecule_id'] for row in _pc_guard_sample]
        or len(set(_pc_guard_test.spectrum_id)) != len(_pc_guard_test)
        or set(_pc_guard_test.ionization_mode) != {{'positive'}} or set(_pc_guard_test.adduct) != {{{expected_adduct!r}}}):
    raise ValueError('Unexpected anonymous RIKEN spectrum or placeholder roster')
del _pc_guard_test, _pc_guard_sample
"""
    return masks.rewrite(source, anchor, mount + '\n' + anchor)


def mask_apex(masks, source):
    source = patch_apex(source)
    source = masks.rewrite(source, '    refs = []  # list of tuples:',
                           '    _pc_guard_apex_filter.clear()\n    refs = []  # list of tuples:')
    source = masks.rewrite(source, '            for idx, row in meta_df.iterrows():',
                           """            for idx, row in meta_df.iterrows():
                if not _four_mask.reference_origin_allowed(*(row.get(c) for c in
                        ('source_library','library','source','record_id','spectrum_id','dataset','authors'))):
                    _pc_guard_apex_filter['A_source_removed'] += 1
                    continue""")
    source = masks.rewrite(source, "columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']",
                           "columns=['smiles','exact_mass','ion_mode','mzs','intensities','is_casmi_subset',"
                           "'source_institution','authors','precursor_mz']")
    source = masks.rewrite(source, '            for row in mb_df.itertuples(index=False):',
                           """            for row in mb_df.itertuples(index=False):
                if not _four_mask.reference_origin_allowed(row.source_institution, row.authors):
                    _pc_guard_apex_filter['B_source_removed'] += 1
                    continue""")
    source = masks.rewrite(source, '                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))',
                           """                    if _four_mask.copied_spectrum(prec, mz_p, it_p**2):
                        _pc_guard_apex_filter['A_near_copy_removed'] += 1
                        continue
                    _pc_guard_apex_filter['A_retained'] += 1
                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))""")
    source = masks.rewrite(source, "                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))",
                           """                    ref_prec = float(row.precursor_mz) if pd.notna(row.precursor_mz) else prec
                    if _four_mask.copied_spectrum(ref_prec, mz_p, it_p):
                        _pc_guard_apex_filter['B_near_copy_removed'] += 1
                        continue
                    _pc_guard_apex_filter['B_retained'] += 1
                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))""")
    return ('from collections import Counter\n_pc_guard_apex_filter = Counter()\n' + source
            + "\n(ROOT/'pc_guard_post_apex.csv').write_bytes((ROOT/'submission.csv').read_bytes())\n")


def prepare_book(book, bridge_pin, seal, *, bridge_slug=BRIDGE, blocked_sources=('riken', 'nist'),
                 expected_adduct='[M+H]+'):
    helpers = run_path(str(HERE.parent / 'final_native_top5_production/build_koushik.py'))
    masks = helpers['masks']

    def edit(i, old, new):
        masks.set_cell(book, i, masks.rewrite(masks.cell(book, i), old, new))

    def capture(inner):
        j = 36
        cell = masks.cell(inner, j)
        cell = masks.rewrite(cell, 'or reference_mask.copied_spectrum(prec, x, y)):',
                             "or reference_mask.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):")
        masks.set_cell(inner, j, cell)

    bootstrap = masks.route_engine(book, bundle_index=4, driver_index=5, patch_inner=capture,
                                   allow_empty_extension=True)
    setup = masks.cell(book, 1)
    begin, end = setup.index('COMP = next('), setup.index('_ids = pd.read_parquet(COMP')
    edit(1, setup[begin:end], mount_source(masks, bootstrap, bridge_pin, seal,
                                          bridge_slug=bridge_slug, blocked_sources=blocked_sources,
                                          expected_adduct=expected_adduct))
    edit(1, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'", 'assert IS_RERUN\nRUN_PIPELINE = True')
    edit(13, "pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14'])",
         "pd.read_parquet(os.environ['PANEL_ORIGINAL_TRAIN'], columns=['inchikey14'])")
    for filename in ('train.parquet', 'test.parquet'):
        edit(14, f'Path(inp).rglob("{filename}")', f'[COMP / "{filename}"]')
    edit(15, "glob.glob(inp + '/**/test.parquet', recursive=True)", "[str(COMP / 'test.parquet')]")
    masks.set_cell(book, 15, mask_apex(masks, masks.cell(book, 15)))
    for index in (19, 20):
        edit(index, 'Path(inp).rglob(name)', '[COMP / name]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    for index in (21, 22):
        edit(index, 'Path(inp).rglob("train.parquet")', '[COMP / "train.parquet"]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    edit(22, 'def ex_run(', '_pc_guard_e180_tiers = None\n\ndef ex_run(')
    edit(22, '            tier_a, tier_b, info = ex_sets(train, inp, deadline)',
         "            tier_a, tier_b, info = ex_sets(os.environ['PANEL_ORIGINAL_TRAIN'], inp, deadline)\n"
         '            global _pc_guard_e180_tiers\n            _pc_guard_e180_tiers = (tier_a, tier_b, _EX_TIER_B)')
    for index, stage in ((20, 'uniq'), (21, 'npx'), (22, 'e180x')):
        stage_copy = f"from pathlib import Path\n(ROOT/'pc_guard_pre_{stage}.csv').write_bytes((ROOT/'submission.csv').read_bytes())\n"
        masks.set_cell(book, index, stage_copy + masks.cell(book, index))
    edit(23, '    res = sub.copy(); res[\'smiles\'] = new',
         """    (Path(work) / 'pc_guard_vt_route.json').write_text(json.dumps(dict(
        active=sorted(strat) if strat is not None else sorted(sub.molecule_id), failures=int(bad),
        neural_weights=[float(t[1]) for t in cfg['NEURAL']], prior=cfg['W_LP'])))
    res = sub.copy(); res['smiles'] = new""")
    edit(23, "if not _vt_rerun or VT_CFG.get('LOUD'):", 'if True:')
    tail = """from collections import Counter
from functools import lru_cache
from pathlib import Path

(ROOT/'koushik_stock.csv').write_bytes((ROOT/'submission.csv').read_bytes())
"""
    tail += f'PC_GUARD_SOURCE_SHA = {BASE_SHA!r}\n'
    definitions = ((HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'),
                   (HERE / 'npx_cascade.py', 'align_overlay'), (HERE / 'pc_positions.py', 'consensus_allocation'),
                   (HERE / 'production_v80_guarded_npx.py', 'v4_eligible'))
    tail += '\n\n'.join(definition(path, name) for path, name in definitions)
    tail += (HERE / 'pc_guard_riken_archive.source').read_text()
    book['cells'].append(dict(id='riken-pc-guard-archive', cell_type='code', metadata={},
                              outputs=[], execution_count=None, source=tail.splitlines(keepends=True)))
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell.get('id', f'{SLUG}:{index}'), 'exec')
            cell.update(outputs=[], execution_count=None)
    return book


def build(original, bridge, output):
    ref, bridge_pin, seal = read_bridge(bridge)
    source = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    config = (original / 'kernel-metadata.json').read_bytes()
    if sha256(source).hexdigest() != BASE_SHA or sha256(config).hexdigest() != META_SHA:
        raise ValueError('The authored v80 source or original T4 assets differ')
    book = prepare_book(json.loads(source), bridge_pin, seal)
    packed = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(packed) >= 1_000_000:
        raise ValueError('The blind archive exceeds Kaggle notebook source size')
    meta = json.loads(config)
    if meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']:
        raise ValueError('An offline T4 notebook is required')
    meta.pop('id_no')
    meta.update(id=f'jiyujia/{SLUG}', title=SLUG, code_file='experiment.ipynb', is_private=True)
    meta['kernel_sources'].append(ref)
    options = (json.dumps(meta, indent=2) + '\n').encode()
    package = dict(status='PACKAGED', candidate=meta['id'], private=True, competition_submission=False,
                   machine_shape=meta['machine_shape'], v80_source_sha256=BASE_SHA,
                   v80_metadata_sha256=META_SHA, notebook_sha256=sha256(packed).hexdigest(),
                   metadata_sha256=sha256(options).hexdigest(), output_bytes=len(packed), bridge=ref,
                   bridge_sha256=bridge_pin, query_sha256=seal['output_sha256']['test.parquet'],
                   identity_audit_sha256=seal['identity_audit_sha256'], cases=seal['cases'], scans=seal['scans'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'experiment.ipynb').write_bytes(packed)
    (output / 'kernel-metadata.json').write_bytes(options)
    (output / 'candidate_seal.json').write_text(json.dumps(package, indent=2) + '\n')
    return package


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--bridge', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
