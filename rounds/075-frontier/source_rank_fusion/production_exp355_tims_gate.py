"""Package an instrument-gated final Exp355 layer and a paired Kaggle smoke."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from textwrap import indent

import e180121_v80_c41_physical_head as measured
import exp355_terminal_e180121_fresh as held
import exp355_terminal_physical as cached
import mb110_v80_first_formula_physics as physical
import production_exp355_producer_alias as producer
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
OWNER = producer.OWNER
SLUG = 'enveda-075-exp355-timstof-terminal'
SMOKE = SLUG + '-smoke'
RESULT = 'exp355_tims_gate_smoke.json'
ASSETS = ('ahmedberatozer/casmi26-iceberg/1', 'ahmedberatozer/casmi26-glacier/1')
PRESEED = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
POLICY = ('The terminal physical stage only receives intact original requests whose parent-covered '
          'scans all explicitly use timsTOF, native positive [M+H]+, and matching original singleton '
          '20, 40, or 60 eV. The gate operates before either model. Out-of-domain rows retain the '
          'preterminal prediction field. All prior stages, original VT source, budgets and fusion '
          'weights stay as in the attributable Exp355 parent.')


def tims_scan_reason(scan):
    from math import isfinite
    import re

    if scan['mode'] != 'positive' or scan['adduct'] != '[M+H]+':
        return 'adduct'
    if (scan['instrument'] or '').strip().casefold() != 'timstof':
        return 'instrument'
    if (scan['ce_units'] or '').strip().casefold() != 'ev':
        return 'energy'
    ce = scan['ce_ev']
    native = re.sub(r'\s*eV\s*$', '', scan['ce_orig'] or '', flags=re.I).strip('[]() ')
    if not (ce and len(ce) == 1 and ce[0] in (20., 40., 60.)
            and re.fullmatch(r'\d+(?:\.\d+)?', native) and float(native) == ce[0]):
        return 'energy'
    if (not isfinite(scan['prec']) or scan['prec'] <= 1.007276466621
            or len(scan['mz']) < 4 or len(scan['mz']) != len(scan['it'])
            or not all(isfinite(value) for name in ('mz', 'it') for value in scan[name])):
        return 'spectrum'
    return None


def tims_requests(items):
    from collections import Counter

    eligible, reasons = [], Counter()
    for item in items:
        reasons_for_case = {reason for scan in item['spectra'] if (reason := tims_scan_reason(scan))}
        if item['spectra'] and not reasons_for_case:
            eligible.append(item)
        else:
            reasons.update(reasons_for_case or {'no_parent_covered_scans'})
    return eligible, dict(sorted(reasons.items()))


def terminal_cell(text):
    anchor = '        if _cands_by_mid:\n'
    request = '            _items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)\n'
    end_anchor = '        else:\n            print("ICE+GL: no multi-isomer groups (fast commit placeholder), skipping.", flush=True)\n'
    if any(text.count(old) != 1 for old in (anchor, request, end_anchor)):
        raise ValueError('The exact author terminal entry changed')
    start = text.index(request)
    stop = text.index(end_anchor, start)
    body = text[start + len(request):stop]
    reject = '                _cands = _all_cands_by_mid.get(_mid, [])\n'
    unchanged = ('                if _mid not in _tims_mids:\n'
                 '                    _new_preds.append(str(getattr(_row, _col)))\n'
                 '                    continue\n')
    write = '            _sub_df[_col] = _new_preds\n            _sub_df.to_csv(_sub_path, index=False)\n'
    if body.count(reject) != 1 or body.count(write) != 1:
        raise ValueError('The author final assembly changed')
    body = body.replace(reject, unchanged + reject, 1)
    body = body.replace(write, '            if _n_reranked:\n' + indent(write, '    '), 1)
    gate = ('            _tims_parent_items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)\n'
            '            _items, _tims_rejected = tims_requests(_tims_parent_items)\n'
            '            _tims_mids = {item["mid"] for item in _items}\n'
            '            print("[terminal-timsTOF]", dict(parent_requests=len(_tims_parent_items),\n'
            '                  eligible=len(_items), reject_reasons=_tims_rejected), flush=True)\n'
            '            if _items:\n')
    replacement = gate + indent(body, '    ')
    helpers = getsource(tims_scan_reason) + '\n\n' + getsource(tims_requests) + '\n\n'
    return helpers + text[:start] + replacement + text[stop:]


def build_production(out, source, metadata):
    with TemporaryDirectory(prefix='exp355-tims-parent-') as work:
        parent = Path(work) / 'exact'
        packaged = producer.build(parent, source, metadata)
        book = json.loads((parent / 'experiment.ipynb').read_bytes())
        meta = json.loads((parent / 'kernel-metadata.json').read_bytes())
    cells = book['cells']
    index = 29
    cells[index]['source'] = terminal_cell(''.join(cells[index]['source'])).splitlines(keepends=True)
    for i, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{i}', 'exec')
    payload = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(payload) >= 1_000_000:
        raise ValueError('The gated notebook exceeds the Kaggle source size limit')
    meta.update(id=f'{OWNER}/{SLUG}', title=SLUG)
    return write_package(out, meta, payload, dict(policy=POLICY, device=packaged['device'],
                         source_ref=packaged['source_ref'], source_sha256=packaged['source_sha256'],
                         producer_ref=packaged['producer_ref'], producer_checkpoint=packaged['producer_checkpoint'],
                         vt_weights=packaged['preserved_vt_weights'], parent_runtime_sha256=packaged['runtime_sha256'],
                         changed_author_cells=[27, 29], parent_delta_cells=[29]))


def smoke(pins, production_pin):
    import pandas as pd
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Expected the metric chemistry environment and no labels')
    RDLogger.DisableLog('rdApp.*')
    _, _, stock = archive(pins)
    held_seal = checked(mounted(inputs, pins['bridge_ref'], BRIDGE_SEAL), pins['bridge_sha256'])
    held_rows = pd.read_parquet(checked(held_seal.with_name('test.parquet'), QUERY_SHA))
    comp, = {p.resolve() for p in inputs.rglob('test.parquet') if COMPETITION.lower() in map(str.lower, p.parts)}
    visible = pd.read_parquet(comp)
    packages = {}
    for model, (dataset, wrapper, files) in MODEL_PINS.items():
        package, = (p.parent for p in inputs.rglob(wrapper) if dataset in p.parts
                    and 'casmi26-attributed-v4g-reproduction-assets' not in p.parts)
        for file, pin in files.items():
            checked(package / file, pin)
        packages[model] = package
    ice = original_helper(packages['ice'], 'ice')
    gl = original_helper(packages['gl'], 'gl')
    visible_items = ice.build_ice_input(visible, dict.fromkeys(visible.molecule_id.astype(str), []), covered_only=True)
    visible_pass, visible_reasons = tims_requests(visible_items)
    want = ('molecule_id', 'spectrum_id', 'instrument_type', 'adduct', 'ionization_mode', 'collision_energy_ev',
            'collision_energy_orig', 'collision_energy_orig_units', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities')
    if set(want) - set(visible.columns) or (len(visible), len(visible_items)) != (1213, 400):
        raise ValueError('Unexpected official visible test layout')

    candidates, formulas = {}, {}
    for mid, slate in sorted(stock.items()):
        forms = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(smi)) is not None else '' for smi in slate]
        lines = ice.ice_candidates(slate, forms, top_n=25)
        if lines:
            candidates[mid] = lines
            formulas[mid] = forms
    held_items = ice.build_ice_input(held_rows, candidates, covered_only=True)
    held_pass, held_reasons = tims_requests(held_items)
    if len(held_rows) != SCANS or len(held_pass) != len(candidates) or held_reasons:
        raise ValueError('The gate must retain every candidate-bearing certified E180121 request')
    mids = [item['mid'] for item in held_pass[:12]]
    kept = set(mids[::2])
    control = mids[1::2]
    mixed = held_rows.loc[held_rows.molecule_id.isin(mids)].copy()
    mixed.loc[mixed.molecule_id.isin(control[:2]), 'instrument_type'] = 'Orbitrap'
    mixed.loc[mixed.molecule_id.isin(control[2:4]), 'collision_energy_orig_units'] = 'NCE'
    mixed.loc[mixed.molecule_id.isin(control[4:]), 'adduct'] = '[M+Na]+'
    parent = ice.build_ice_input(mixed, {mid: candidates[mid] for mid in mids}, covered_only=True)
    gated, reasons = tims_requests(parent)
    trimmed = ice.build_ice_input(mixed.loc[mixed.molecule_id.isin(kept)],
                                 {mid: candidates[mid] for mid in mids if mid in kept}, covered_only=True)
    expected = [item for item in held_pass if item['mid'] in kept]
    if (gated != trimmed or gated != expected or len(gated) != 6 or len(parent) != 12
            or reasons != {'adduct': 2, 'energy': 2, 'instrument': 2}):
        raise ValueError('The gate altered the original retained request or accepted a rejected control')

    outputs = {}
    metadata = {}
    with TemporaryDirectory(prefix='tims-gate-', dir=out) as work:
        site = Path(work) / 'ice_site'
        _claw_preseed_site(str(packages['ice']), str(site))
        for arm, items in (('parent', parent), ('gated', gated)):
            outputs[arm], metadata[arm] = {}, {}
            for name, helper in (('ice', ice), ('gl', gl)):
                target = Path(work) / f'{arm}_{name}'
                opts = dict(workdir=str(target), device='cuda', site=str(site), budget_s=1500.)
                if name == 'ice':
                    helper.run_ice(str(packages['ice']), items, **opts)
                else:
                    helper.run_gl(str(packages['gl']), items, wheels=str(packages['ice'] / 'wheels'), **opts)
                output_file, outputs[arm][name], metadata[arm][name] = read_native(name, target)
                if output_file.read_bytes() != json.dumps(items).encode():
                    raise ValueError('Forward did not consume the exact author request wire')

    numeric = {}
    for name in ('ice', 'gl'):
        pairs = [(a, outputs['gated'][name][mid][s]) for mid in kept
                 for s, a in outputs['parent'][name][mid].items()]
        if any(a is None or b is None for a, b in pairs):
            raise ValueError('Incomplete model coverage on a retained candidate')
        numeric[name] = dict(positions=len(pairs), max_abs=max(abs(a-b) for a, b in pairs),
                             bit_equal=sum(a == b for a, b in pairs))
    parity = Counter()
    for mid in mids:
        slate = stock[mid]
        base = list(range(len(slate)))
        arguments = (slate, None, [1. / i for i in range(1, len(slate) + 1)], formulas[mid])
        original = gl.rerank_multi(*arguments, [outputs['parent'][m][mid] for m in MODELS],
                                   [.5, .5], top_n=25, min_covered=2)
        gated_rank = gl.rerank_multi(*arguments, [outputs['gated'][m].get(mid, {}) for m in MODELS],
                                     [.5, .5], top_n=25, min_covered=2)
        if sorted(gated_rank) != base:
            raise ValueError('The terminal gate altered candidate membership')
        if mid in kept:
            parity.update(eligible_ranks_equal=original == gated_rank, eligible_parent_changed=original != base)
        else:
            parity.update(rejected_preterminal_equal=gated_rank == base, rejected_parent_changed=original != base)
    if parity['eligible_ranks_equal'] != 6 or parity['rejected_preterminal_equal'] != 6:
        raise ValueError('Subsetting changed an eligible rank or moved an ineligible list')
    report = dict(status='verified_smoke', policy=POLICY, competition_submission=False, labels_mounted=False,
                  production_runtime_sha256=production_pin, runtime_sha256=digest(Path(__file__)),
                  visible_schema={name: str(visible[name].dtype) for name in want},
                  visible_cases=len(visible_items), visible_scans=len(visible), visible_eligible=len(visible_pass),
                  visible_rejected_reasons=visible_reasons, held_scans=len(held_rows), held_eligible=len(held_pass),
                  held_candidates=len(candidates), synthetic_rejected=reasons, exact_eligible_wire=True,
                  parity=dict(parity), forward_differences=numeric, forwards=metadata)
    raw = (json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **report)), flush=True)


def build_smoke(out, source, metadata):
    with TemporaryDirectory(prefix='exp355-tims-smoke-') as work:
        package = build_production(Path(work) / 'candidate', source, metadata)
        schema = json.loads((Path(work) / 'candidate' / 'kernel-metadata.json').read_bytes())
    competition, = schema['competition_sources']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    pins = measured.build_inputs()
    archive = json.loads((producer.REFS / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
    original = json.loads((producer.REFS / '075-e180121-v80-c41-public-grade-2026-11-30.json').read_bytes())
    const = dict(COMPETITION=competition, RESULT=RESULT, POLICY=POLICY, MODELS=('ice', 'gl'),
                 MODEL_PINS=MODEL_PINS, CASES=held.measured.source.CASES, SCANS=held.measured.source.SCANS,
                 QUERY_SHA=held.measured.source.QUERY_SHA, SOURCE_SHA=held.measured.source.BASE_SHA,
                 BRIDGE_SEAL=held.measured.source.SEAL, ARCHIVE_SEAL=cached.stage.ARCHIVE_SEAL,
                 GPU_MANIFEST=cached.stage.GPU_MANIFEST, GPU_SHA=archive['result']['gpu_archive_sha256'],
                 STOCK_PIN=original['result']['pins']['stock_sha256'])
    header = ('import csv,glob,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
              'from io import StringIO\nfrom math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = [header, common['METRIC_BOOTSTRAP'], physical.installer(),
            functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            functions(HERE / 'npx_head_protection.py', ('rankings',)),
            functions(HERE.parent / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
            functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            functions(HERE / 'v80_depth_forward.py', ('read_native',)),
            *map(getsource, (held.archive, tims_scan_reason, tims_requests, smoke)),
            '\n'.join(f'{k}={v!r}' for k, v in const.items()), f'smoke({pins!r}, {package["runtime_sha256"]!r})']
    blob = ('\n\n'.join(code) + '\n').encode()
    compile(blob, SMOKE, 'exec')
    meta = dict(id=f'{OWNER}/{SMOKE}', title=SMOKE, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                kernel_sources=[pins['archive_ref'], pins['bridge_ref']], competition_sources=[competition],
                dataset_sources=[common['WHEEL'] + '/1', *ASSETS, PRESEED], docker_image=schema['docker_image'])
    return write_package(out, meta, blob, dict(policy=POLICY, stage='smoke', device='NvidiaTeslaT4',
                         production_runtime_sha256=package['runtime_sha256'], outputs=[RESULT]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('production', 'smoke'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    options = vars(parser.parse_args())
    stage = options.pop('stage')
    print(json.dumps((build_production if stage == 'production' else build_smoke)(**options), allow_nan=False))
