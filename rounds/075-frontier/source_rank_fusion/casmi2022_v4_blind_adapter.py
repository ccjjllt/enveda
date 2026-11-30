"""Build an offline v4 and paired C41 probe on the sealed CASMI 2022 missing-CE scans."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from pc_guard_riken_stage import INPUT_COLUMNS, INPUT_FILES, mask_apex
from production import BASE_SHA as STOCK_SHA
from production_npx import replace_once
from production_v80_c34_depth import archived_literal, patch_runner, patch_selection, serialize
from production_v80_c34_forward import stage_source
from production_v80_dual_margin import BASE_SHA, INNER_SHA, META_SHA, patch_e180x, patch_npx, patch_vt, tail_source
from production_v80_guarded_npx import patch_apex


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-casmi2022-v4-missing-ce'
BLIND_SLUG = 'enveda-075-casmi2022-holdout-blind'
BLIND_REF = f'jiyujia/{BLIND_SLUG}/1'
BLIND_FILE = 'casmi2022_holdout_blind_manifest.json'
BLIND_PIN = 'f2e7fb9ff25d717234e589dcf783aa2d1a68fc3affc8fb1af223986086cda4b7'
QUERY_PIN = 'f4dd0615164b26c8b710e930bf06a50d27f623d2866727c265e178dbc73de804'
SAMPLE_PIN = '5e3012532bd46be01736bbf0747a57892d195b1018f51f6a9a948f5937e32dfe'
ROSTER_PIN = 'd3fcdcfc12dd831fd1d56cbe5f01d4f41bfde8c7e5c6e91cc8201f3875d8f31b'
CASES = 177
BLOCKED_ORIGINS = ('casmi2022', 'casmi22', 'nist')
BLIND_SEAL = 'casmi2022_v4_prediction_seal.json'
PREDICTIONS = 'casmi2022_v4_predictions.json'
LABEL_REF = 'jiyujia/enveda-075-casmi2022-holdout-labels/1'
LABEL_MANIFEST = 'casmi2022_holdout_labels_manifest.json'
LABEL_MANIFEST_PIN = 'bd40a4b6b1dd2b2eb10f52d376eedf541df855f4b4dc2c0def88475efb5bdf6d'
LABEL_FILE = 'casmi2022_holdout_labels.csv'
LABEL_PIN = '53b100ffae2ad0adb38426af002979cbba6452fa3927f82bb6ccd42ad1f10c98'
EXPOSURE_FILE = 'casmi2022_holdout_exposure_result.json'
SCORE_FILE = 'casmi2022_v4_holdout_score.json'
RANKS_FILE = 'casmi2022_v4_holdout_ranks.csv'


def read_blind_inputs(inputs, panel, work):
    import csv
    from io import StringIO
    import re

    import pyarrow.parquet as pq

    manifest_path, = {p.resolve() for p in inputs.rglob(BLIND_FILE) if BLIND_SLUG in p.parts}
    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes).hexdigest() != BLIND_PIN:
        raise ValueError('The mounted CASMI blind seal differs')
    manifest = json.loads(manifest_bytes)
    if (manifest['status'] != 'sealed' or manifest['mode'] != 'blind' or manifest['labels_exported']
            or manifest['cases'] != CASES or manifest['scans'] != CASES or manifest['ce_missing'] != CASES
            or manifest['measured_ce_ev'] or manifest['measured_ce_nce']
            or manifest['instrument_unknown'] != CASES or manifest['cohort_roster_sha256'] != ROSTER_PIN
            or set(manifest['outputs']) != {'test.parquet', 'sample_submission.csv'}
            or any(inputs.rglob('casmi2022_holdout_labels.csv'))):
        raise ValueError('CASMI prediction requires the isolated missing-CE blind asset')
    for filename, digest in (('test.parquet', QUERY_PIN), ('sample_submission.csv', SAMPLE_PIN)):
        raw = manifest_path.with_name(filename).read_bytes()
        if (manifest['outputs'][filename] != dict(bytes=len(raw), sha256=digest)
                or sha256(raw).hexdigest() != digest):
            raise ValueError(f'Unexpected CASMI input bytes for {filename}')
        (panel / filename).write_bytes(raw)
    table = pq.read_table(panel / 'test.parquet')
    reader = csv.DictReader(StringIO((panel / 'sample_submission.csv').read_text()))
    sample = list(reader)
    ids = table['molecule_id'].to_pylist()
    scan_ids = table['spectrum_id'].to_pylist()
    if (set(table.column_names) != INPUT_COLUMNS or reader.fieldnames != ['molecule_id', 'smiles']
            or len(ids) != CASES or ids != sorted(set(ids))
            or any(not re.fullmatch(r'm_[0-9a-f]{24}', mid) for mid in ids)
            or sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest() != ROSTER_PIN
            or ids != [row['molecule_id'] for row in sample] or any(row['smiles'] != 'CCO' for row in sample)
            or len(set(scan_ids)) != CASES or any(not re.fullmatch(r's_[0-9a-f]{24}', sid) for sid in scan_ids)
            or set(table['adduct'].to_pylist()) != {'[M+H]+'}
            or set(table['ionization_mode'].to_pylist()) != {'positive'}
            or table['collision_energy_ev'].null_count != CASES
            or table['collision_energy_orig'].null_count != CASES
            or set(table['collision_energy_orig_units'].to_pylist()) != {'unknown'}
            or set(table['instrument_type'].to_pylist()) != {'unknown'}):
        raise ValueError('The exact opaque roster or missing acquisition fields changed')
    (work / BLIND_FILE).write_bytes(manifest_bytes)


def setup_source(masks, bootstrap):
    reference = (HERE / 'pc_guard_riken_references.source').read_text()
    reference = replace_once(reference, "if not stats['retained'] or not stats['source_removed']:",
                             "if not stats['retained']:")
    with TemporaryDirectory(prefix='casmi2022-reference-bootstrap-') as tmp:
        root = Path(tmp)
        for filename in INPUT_FILES:
            (root / filename).touch()
        groups = root / 'groups.json'
        groups.write_text(json.dumps(dict(blocked_keys=[], blocked_scaffolds=[], blocked_sources=BLOCKED_ORIGINS)))
        source = masks.prepare_source(root, groups, bootstrap, reference)
    assignment = masks.assignment(source, '_four_blobs')
    blobs = ast.literal_eval(assignment.value)
    for filename in INPUT_FILES:
        blobs.pop(filename)
    source = replace_once(source, ast.get_source_segment(source, assignment), f'_four_blobs = {blobs!r}')
    constants = ('BLIND_SLUG', 'BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'SAMPLE_PIN', 'ROSTER_PIN', 'CASES', 'INPUT_COLUMNS')
    helper = ('from hashlib import sha256\n'
              + '\n'.join(f'{name} = {globals()[name]!r}' for name in constants if name != 'INPUT_COLUMNS')
              + f'\nINPUT_COLUMNS = set({sorted(INPUT_COLUMNS)!r})\n\n' + getsource(read_blind_inputs))
    marker = "_four_raw, = {p.resolve() for p in Path('/kaggle/input').rglob('train.parquet')"
    return replace_once(source, marker, helper + '\nread_blind_inputs(INPUT, _four_root, ROOT)\n' + marker)


def write_predictions(work):
    import csv
    from io import StringIO
    from time import time as now

    from rdkit import rdBase

    def check_file(name):
        return sha256((work / name).read_bytes()).hexdigest()

    def read(name):
        return json.loads((work / name).read_bytes())

    def csv_slates(name):
        reader = csv.DictReader(StringIO((work / name).read_text()))
        rows = list(reader)
        slates = {r['molecule_id']: r['smiles'].split(';') for r in rows}
        if reader.fieldnames != ['molecule_id', 'smiles'] or list(slates) != SAMPLE_IDS or len(rows) != CASES:
            raise ValueError(f'Unexpected complete prediction roster in {name}')
        return slates

    engine, outer = read('v43_execution_receipt.json'), read('execution_receipt.json')
    c41 = read('v80_nofill_c41_production_receipt.json')
    created = read('four_reference_audit.json')
    ext = read('four_inner_reference.json')
    if (not IS_RERUN or not PIPELINE_DONE or not NEURAL_OK or 'Tesla T4' not in GPU
            or rdBase.rdkitVersion != '2026.03.3'
            or len(SAMPLE_IDS) != CASES or len(set(SAMPLE_IDS)) != CASES
            or sorted(engine['processed_ids']) != sorted(SAMPLE_IDS) or engine['test']['sha256'] != QUERY_PIN
            or engine['processed_test']['sha256'] != QUERY_PIN or not engine['scoring_rerun']
            or engine['main_errors'] or engine['placeholder_rows']
            or not outer['is_full_run'] or outer['processed_molecules'] != CASES
            or c41['status'] != 'applied' or c41['processed'] != CASES
            or c41['output_sha256'] != check_file('casmi2022_v4.csv')
            or created['retained'] <= 0 or ext['error'] is not None):
        raise ValueError('The source/copy-masked v4 baseline did not fully score the exact CASMI byte roster')

    base = csv_slates('casmi2022_v4.csv')
    head = csv_slates('casmi2022_head.csv')
    tail = csv_slates('casmi2022_tail6.csv')
    head_audit = read('v80_dual_margin_receipt.json')
    tail_audit = read('v80_depth_production_receipt.json')
    if (head_audit['v4_sha256'] != check_file('casmi2022_v4.csv')
            or head_audit['submission_sha256'] != check_file('casmi2022_head.csv')
            or tail_audit['input_sha256'] != check_file('casmi2022_v4.csv')
            or tail_audit['output_sha256'] != check_file('casmi2022_tail6.csv')
            or len(_v4_guarded - set(base))):
        raise ValueError('The paired arms did not use the same completed v4 base')
    identify = identity_function()
    predictions = {}
    for mid, v4 in base.items():
        capped = tail[mid]
        swapped = head[mid]
        if not 1 <= len(v4) == len(swapped) == len(capped) <= 25 or not all(v4 + swapped + capped):
            raise ValueError(f'Invalid candidate budget at {mid}')
        old_keys = [identify(s) for s in v4]
        if None in old_keys or len(set(old_keys)) != len(v4):
            raise ValueError(f'Invalid official baseline identity at {mid}')
        changed = [i for i, (a, b) in enumerate(zip(v4, swapped, strict=True)) if a != b]
        if changed and (mid not in _v4_guarded or len(changed) != 2 or changed[0] != 0 or changed[1] not in range(1, 5)
                        or swapped[0] != v4[changed[1]] or swapped[changed[1]] != v4[0]):
            raise ValueError(f'Invalid native head permutation at {mid}')
        tail25, stack6, stack25 = v4, swapped, swapped
        nominee = None
        if capped != v4:
            nominee = capped[5]
            key = identify(nominee)
            if (mid not in _v4_guarded or len(v4) != 25 or capped != v4[:5] + [nominee] + v4[5:-1]
                    or key is None or key in old_keys or tail_audit['changed'][mid]['nominee'] != nominee):
                raise ValueError(f'Invalid native reserve insertion at {mid}')
            tail25 = v4[:-1] + [nominee]
            stack6 = swapped[:5] + [nominee] + swapped[5:-1]
            stack25 = swapped[:-1] + [nominee]
        predictions[mid] = dict(v4=v4, head=swapped, tail6=capped, tail25=tail25, stack6=stack6, stack25=stack25,
                                guarded=mid in _v4_guarded, head_slot=changed[1] + 1 if changed else 0,
                                tail_nominee=nominee)
    counts = dict(guarded=len(_v4_guarded), head=sum(bool(r['head_slot']) for r in predictions.values()),
                  tail=sum(r['tail_nominee'] is not None for r in predictions.values()))
    if (counts['head'] != head_audit.get('actions', {}).get('swapped', 0)
            or counts['tail'] != tail_audit.get('counts', {}).get('inserted_at6', 0)):
        raise ValueError('Action totals conflict with the two model receipts')
    data = json.dumps(predictions, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (work / PREDICTIONS).write_bytes(data)
    artifacts = (BLIND_FILE, PREDICTIONS, 'casmi2022_v4.csv', 'casmi2022_head.csv', 'casmi2022_tail6.csv',
                 'four_reference_audit.json', 'four_inner_reference.json', 'v43_execution_receipt.json',
                 'execution_receipt.json', 'v80_nofill_c41_production_receipt.json',
                 'v80_dual_margin_receipt.json', 'v80_depth_production_receipt.json')
    seal = dict(status='sealed', cases=CASES, scans=CASES, blind_manifest_sha256=BLIND_PIN,
                query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN, no_labels=True, competition_submission=False,
                measured_ce=0, unknown_instrument=CASES, elapsed_s=round(now() - NB_T0, 2),
                experiment_scope='Unmodified model handling of authentic missing collision energy and instrument. No CE imputation.',
                reference_scope='Known CASMI 2022/NIST origins and query-derived near copies excluded. Pretrained exposure unresolved.',
                head_status=head_audit['status'], head_reason=head_audit.get('reason'),
                tail_status=tail_audit['status'], tail_reason=tail_audit.get('reason'), actions=counts,
                hashes={name: check_file(name) for name in artifacts})
    (work / BLIND_SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(seal, flush=True)


def build(base, author, out):
    raw = (base / 'experiment.ipynb').read_bytes()
    config = (base / 'kernel-metadata.json').read_bytes()
    author_raw = author.read_bytes()
    if (sha256(raw).hexdigest(), sha256(config).hexdigest(), sha256(author_raw).hexdigest()) != (BASE_SHA, META_SHA, STOCK_SHA):
        raise ValueError('Expected the exact preflighted v4 and its original public source')
    book, meta = json.loads(raw), json.loads(config)
    original_cell15 = ''.join(json.loads(author_raw)['cells'][15]['source'])
    masks = run_path(str(HERE.parent / 'final_native_top5_production/build_koushik.py'))['masks']
    capture = run_path(str(HERE.parent / 'final_native_top5_production/build.py'))['CAPTURE']

    def edit(i, before, after):
        masks.set_cell(book, i, replace_once(masks.cell(book, i), before, after))

    if archived_literal(masks.cell(book, 4), 'FROZEN_SHA256')[1] != INNER_SHA:
        raise ValueError('Expected the exact v4 candidate generation engine')

    def capture_inner(inner):
        for index, filename in ((34, 'depth'), (36, 'reference'), (41, 'physical')):
            source = masks.cell(inner, index)
            if filename == 'depth':
                for name, patch in (('V17_PATCH', patch_selection), ('RUNNER', patch_runner)):
                    token, value = archived_literal(source, name)
                    updated = patch(value)
                    compile(updated, name, 'exec')
                    source = replace_once(source, token, repr(updated))
            elif filename == 'reference':
                source = replace_once(source, 'or reference_mask.copied_spectrum(prec, x, y)):',
                                      "or reference_mask.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):")
            else:
                source += capture
            compile(source, f'{SLUG}:inner{index}', 'exec')
            masks.set_cell(inner, index, source)

    bootstrap = masks.route_engine(book, bundle_index=4, driver_index=5, patch_inner=capture_inner,
                                   allow_empty_extension=True)
    setup = masks.cell(book, 1)
    start, end = setup.index('COMP = next('), setup.index('_ids = pd.read_parquet(COMP')
    edit(1, setup[start:end], setup_source(masks, bootstrap))
    edit(1, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'", 'assert IS_RERUN\nRUN_PIPELINE = True')
    edit(13, "pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14'])",
         "pd.read_parquet(os.environ['PANEL_ORIGINAL_TRAIN'], columns=['inchikey14'])")
    for filename in ('train.parquet', 'test.parquet'):
        edit(14, f'Path(inp).rglob("{filename}")', f'[COMP / "{filename}"]')
    if patch_apex(original_cell15) != masks.cell(book, 15):
        raise ValueError('The v4 APEX guard does not match the pinned author source')
    apex = mask_apex(masks, original_cell15)
    masks.set_cell(book, 15, replace_once(apex, "glob.glob(inp + '/**/test.parquet', recursive=True)",
                                          "[str(COMP / 'test.parquet')]"))
    for index in (19, 20):
        edit(index, 'Path(inp).rglob(name)', '[COMP / name]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    for index, patch in ((21, patch_npx), (22, patch_e180x), (23, patch_vt)):
        masks.set_cell(book, index, patch(masks.cell(book, index)))
    tail, depth_pin = stage_source()
    head = replace_once(tail_source(), "apply_v80_dual_margin(Path('/kaggle/working'))",
                        """_casmi_output = ROOT / 'submission.csv'
_casmi_v4 = _casmi_output.read_bytes()
(ROOT / 'casmi2022_v4.csv').write_bytes(_casmi_v4)
try:
    apply_v80_dual_margin(ROOT)
    (ROOT / 'casmi2022_head.csv').write_bytes(_casmi_output.read_bytes())
finally:
    _casmi_output.write_bytes(_casmi_v4)
""")
    tail = f"""try:
{''.join('    ' + line for line in tail.splitlines(keepends=True))}    (ROOT / 'casmi2022_tail6.csv').write_bytes(_casmi_output.read_bytes())
finally:
    _casmi_output.write_bytes(_casmi_v4)
"""
    final = '\n'.join((head, tail, f'{BLIND_SEAL=}', f'{PREDICTIONS=}', getsource(write_predictions),
                       'write_predictions(ROOT)'))
    book['cells'].append(dict(id='casmi2022-v4-comparison', cell_type='code', metadata={}, execution_count=None,
                              outputs=[], source=final.splitlines(keepends=True)))
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{index}', 'exec')
            cell.update(outputs=[], execution_count=None)
    packed = serialize(book)
    if len(packed) >= 1_000_000:
        raise ValueError('The CASMI private notebook exceeds the Kaggle byte limit')
    meta.update(id=f'jiyujia/{SLUG}', title=SLUG)
    meta['kernel_sources'].append(BLIND_REF)
    options = (json.dumps(meta, indent=2) + '\n').encode()
    package = dict(status='packaged', candidate=meta['id'], cases=CASES, device='T4x2', internet=False, private=True,
                   competition_submission=False, no_labels=True, ce='missing', blind_ref=BLIND_REF,
                   blind_manifest_sha256=BLIND_PIN, query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN,
                   base_v4_sha256=BASE_SHA, inner_sha256=archived_literal(masks.cell(book, 4), 'FROZEN_SHA256')[1],
                   depth_code_sha256=depth_pin, notebook_sha256=sha256(packed).hexdigest(),
                   metadata_sha256=sha256(options).hexdigest(), bytes=len(packed))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(packed)
    (out / 'kernel-metadata.json').write_bytes(options)
    (out / 'candidate_seal.json').write_text(json.dumps(package, indent=2) + '\n')
    return package


def grade_holdout(inputs, out, prediction_ref, prediction_pin, exposure_ref, exposure_pin):
    import csv
    from io import StringIO
    from math import fsum
    import re

    from rdkit import RDLogger

    def mounted(ref, name):
        path, = {p.resolve() for p in inputs.rglob(name) if ref.split('/')[1] in p.parts}
        return path

    def checked(path, pin):
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != pin:
            raise ValueError(f'The frozen result differs: {path.name}')
        return payload

    source = mounted(prediction_ref, BLIND_SEAL)
    seal = json.loads(checked(source, prediction_pin))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != CASES
            or seal['no_labels'] is not True or seal['competition_submission']
            or seal['measured_ce'] or seal['unknown_instrument'] != CASES
            or seal['query_sha256'] != QUERY_PIN or seal['roster_sha256'] != ROSTER_PIN
            or seal['blind_manifest_sha256'] != BLIND_PIN or not 0 < seal['elapsed_s'] <= 9 * 3600):
        raise ValueError('Unexpected prediction scope or an incomplete blind result')
    hashes = seal['hashes']

    def prediction_json(name):
        return json.loads(checked(source.with_name(name), hashes[name]))

    rankings = prediction_json(PREDICTIONS)
    engine = prediction_json('v43_execution_receipt.json')
    execution = prediction_json('execution_receipt.json')
    c41 = prediction_json('v80_nofill_c41_production_receipt.json')
    head = prediction_json('v80_dual_margin_receipt.json')
    tail = prediction_json('v80_depth_production_receipt.json')
    if (len(rankings) != CASES or sorted(rankings) != sorted(engine['processed_ids'])
            or sha256(''.join(mid + '\n' for mid in rankings).encode()).hexdigest() != ROSTER_PIN
            or engine['processed_test']['sha256'] != QUERY_PIN or not engine['scoring_rerun']
            or engine['placeholder_rows'] or engine['main_errors'] or not execution['is_full_run']
            or execution['processed_molecules'] != CASES or c41['status'] != 'applied'
            or c41['processed'] != CASES or c41['output_sha256'] != hashes['casmi2022_v4.csv']
            or head['status'] != seal['head_status'] or tail['status'] != seal['tail_status']):
        raise ValueError('Baseline, C41 or paired phase receipts do not reconcile with the exact full roster')

    head_ready = (head['status'] == 'applied' and head['processed'] == CASES
                  and head['lane_status'] == {'ice': 'ok', 'gl': 'ok'}
                  and sum(head['actions'].values()) == CASES)
    tail_ready = (tail['status'] == 'applied' and tail['cases'] == CASES
                  and sum(tail['counts'].values()) == tail['requested']
                  and tail['requested'] + sum(tail['skips'].values()) == tail['guarded'] == seal['actions']['guarded']
                  and not tail['counts'].get('incomplete_supplemental_scores'))
    arms = ['v4'] + (['head'] if head_ready else []) + (['tail6', 'tail25'] if tail_ready else [])
    if head_ready and tail_ready:
        arms.extend(('stack6', 'stack25'))

    exposure_path = mounted(exposure_ref, EXPOSURE_FILE)
    audit = json.loads(checked(exposure_path, exposure_pin))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)):
        raise ValueError('The exposure audit is not bound to both of these assets')
    eligible = audit['eligible_ids']
    ids = json.loads(checked(exposure_path.with_name(eligible['file']), eligible['sha256']))
    if (not isinstance(ids, list) or len(ids) != audit['case_counts_by_first_exclusion']['eligible']
            or len(set(ids)) != len(ids) or not set(ids) <= set(rankings)
            or any(not re.fullmatch(r'm_[0-9a-f]{24}', mid) for mid in ids)):
        raise ValueError('Unexpected independently audited held-out ID roster')

    labels_path = mounted(LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(labels_path, LABEL_MANIFEST_PIN))
    if (manifest['status'] != 'sealed' or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or manifest['cases'] != CASES
            or manifest['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('The held label asset does not bind the blind roster')
    labels = list(csv.DictReader(StringIO(checked(labels_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if [row['molecule_id'] for row in labels] != list(rankings):
        raise ValueError('Target rows do not correspond to the sealed query order')
    held = set(ids)
    identify = identity_function()
    RDLogger.DisableLog('rdApp.*')
    rows, truth_keys = [], set()
    for row in labels:
        mid = row['molecule_id']
        if mid not in held:
            continue
        truth = identify(row['truth_smiles'])
        if truth is None or truth in truth_keys:
            raise ValueError(f'Unresolved or repeated held identity at {mid}')
        truth_keys.add(truth)
        ranks = {}
        for arm in arms:
            slates = rankings[mid]
            keys = list(map(identify, slates[arm]))
            if not 1 <= len(keys) == len(slates['v4']) == len(set(keys)) <= 25 or None in keys:
                raise ValueError(f'Invalid independent score slate at {mid}/{arm}')
            ranks[arm] = keys.index(truth) + 1 if truth in keys else 0
        rows.append(dict(molecule_id=mid, **ranks))
    if len(rows) != len(ids):
        raise ValueError('The independent grader did not account for every held ID')
    table = out / RANKS_FILE
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['molecule_id', *arms], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    def summarize(arm):
        values = [row[arm] for row in rows]
        mrr = fsum(1 / rank for rank in values if rank) / len(values)
        base = fsum(1 / row['v4'] for row in rows if row['v4']) / len(rows)
        return dict(mrr25=mrr, delta_mrr25=mrr - base, top1=values.count(1),
                    top5=sum(0 < rank <= 5 for rank in values), top25=sum(rank > 0 for rank in values))

    result = dict(status='scored' if rows else 'no_audited_held_rows', cases=len(rows), input_cases=CASES,
                  prediction_ref=prediction_ref, prediction_seal_sha256=prediction_pin,
                  exposure_ref=exposure_ref, exposure_sha256=exposure_pin, eligible_ids_sha256=eligible['sha256'],
                  labels_ref=LABEL_REF, ranks_sha256=sha256(table.read_bytes()).hexdigest(), ce='missing',
                  head_phase_complete=head_ready, head_status=head['status'], head_reason=head.get('reason'),
                  tail_phase_complete=tail_ready, tail_status=tail['status'], tail_reason=tail.get('reason'),
                  metrics={arm: summarize(arm) for arm in arms} if rows else {})
    (out / SCORE_FILE).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result, flush=True)


def build_score(out, prediction_ref, prediction_pin, exposure_ref, exposure_pin):
    import re

    from production import definition

    for ref, pin, slug in ((prediction_ref, prediction_pin, SLUG),
                           (exposure_ref, exposure_pin, 'enveda-075-casmi2022-holdout-exposure')):
        if not re.fullmatch(rf'jiyujia/{slug}/[1-9][0-9]*', ref) or not re.fullmatch('[a-f0-9]{64}', pin):
            raise ValueError(f'Require a completed exact source version and SHA-256 for {slug}')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('BLIND_SEAL', 'BLIND_PIN', 'BLIND_REF', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'PREDICTIONS', 'LABEL_REF',
                 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE',
                 'RANKS_FILE')
    arguments = (prediction_ref, prediction_pin, exposure_ref, exposure_pin)
    runtime = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'import json\nfrom pathlib import Path\nimport subprocess\nimport sys\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'),
        getsource(grade_holdout),
        f'grade_holdout(inputs, Path("/kaggle/working"), *{arguments!r})\n',
    ))
    compile(runtime, SLUG + '-score', 'exec')
    refs = [prediction_ref, exposure_ref, LABEL_REF]
    slug = SLUG + '-score'
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[f"{common['WHEEL']}/1"],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(status='packaged', runtime_sha256=sha256(runtime.encode()).hexdigest(), runtime_bytes=len(runtime),
                kernel_sources=refs, dataset_sources=meta['dataset_sources'], outputs=[SCORE_FILE, RANKS_FILE])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stage = cli.add_subparsers(dest='mode', required=True)
    predict = stage.add_parser('predict')
    for name in ('base', 'author', 'out'):
        predict.add_argument('--' + name, type=Path, required=True)
    score = stage.add_parser('score')
    score.add_argument('--out', type=Path, required=True)
    for name in ('prediction-ref', 'prediction-pin', 'exposure-ref', 'exposure-pin'):
        score.add_argument('--' + name, required=True)
    data = vars(cli.parse_args())
    mode = data.pop('mode')
    print(json.dumps((build if mode == 'predict' else build_score)(**data)))
