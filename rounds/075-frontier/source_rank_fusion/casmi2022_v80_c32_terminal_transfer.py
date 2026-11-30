"""Package original v80 stock and C32-only repair arms on the frozen CASMI missing-CE panel."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_holdout_assets as acquisition
import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
import casmi2022_v80_ce_guard as c32_guard
from casmi2022_v80_ce_guard import CE_GUARD, CE_RETURN, repair_engine
from pc_guard_riken_stage import mask_apex
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from production_v80_c32_ce_guard import CUSTODY, pin_mounts
from production_v80_c45_terminal import META_SHA256, PARENT, PARENT_SHA256
from production_v80_c34_depth import archived_literal, serialize
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-casmi2022-v80-c32-terminal'
ARMS = ('stock', 'guarded')
SEAL = 'casmi2022_v80_c32_terminal_seal.json'
PREDICTIONS = 'casmi2022_v80_c32_terminal.csv'
SOURCES = 'four_source_lists.json'
RESULT = 'casmi2022_v80_c32_terminal_score.json'
EXPECTED_C32_CHANGES = 172
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
POLICY = ('Original v80 terminal under identical source and near-copy holds. The guarded arm alone '
          'uses the finite C32 collision energy fallback to 25 eV. Original APEX, outer priors, '
          'VT order and output writer are retained. Labels are only read by the separate CPU grade.')


def read_slates(raw, ids):
    import csv
    from io import StringIO

    reader = csv.DictReader(StringIO(raw.decode()))
    if reader.fieldnames != ['molecule_id', 'smiles']:
        raise ValueError('Bad terminal column names')
    result = {}
    for row in reader:
        mid, smiles = row['molecule_id'], row['smiles'].split(';')
        if mid in result or not 1 <= len(smiles) <= 25 or not all(smiles):
            raise ValueError(f'Incomplete terminal slate for {mid}')
        result[mid] = smiles
    if sorted(result) != ids:
        raise ValueError('Terminal output did not cover the exact blind roster')
    return result


def export_terminal(work, inputs, arm, engine_sha):
    from time import time as now

    from rdkit import rdBase

    def read(name):
        return json.loads((work / name).read_bytes())

    def pin(name):
        from hashlib import file_digest

        with (work / name).open('rb') as stream:
            return file_digest(stream, 'sha256').hexdigest()

    outer = read('execution_receipt.json')
    runner = read('v43_execution_receipt.json')
    blind = read(BLIND_FILE)
    inner_reference = read('four_inner_reference.json')
    sources = read(SOURCES)
    engine = read('eng_lists.json')
    ids = sorted(SAMPLE_IDS)
    elapsed = round(now() - NB_T0, 2)
    if (any(inputs.rglob(LABEL_FILE)) or not (IS_RERUN and PIPELINE_DONE and NEURAL_OK)
            or rdBase.rdkitVersion != '2026.03.3' or GPU.count('Tesla T4') != 2
            or not 0 < elapsed <= 9 * 3600 or _c32_training_sha != TRAIN_PIN
            or pin(BLIND_FILE) != BLIND_PIN or blind['ce_missing'] != CASES
            or blind['instrument_unknown'] != CASES or blind['labels_exported'] is not False
            or len(ids) != CASES or roster(ids) != ROSTER_PIN
            or not (outer['is_full_run'] and runner['scoring_rerun'])
            or outer['processed_molecules'] != CASES or sorted(runner['processed_ids']) != ids
            or runner['main_errors'] or runner['placeholder_rows']
            or runner['test']['sha256'] != QUERY_PIN or runner['processed_test']['sha256'] != QUERY_PIN
            or pin('eng/casmi_engine.py') != engine_sha or sorted(sources) != ids or sorted(engine) != ids
            or any(not row['engine2'] or row['engine2'] != engine[mid]['smiles'] for mid, row in sources.items())
            or not read('four_reference_audit.json')['retained'] or inner_reference['error'] is not None
            or read('c32_terminal_vt.json')['failures']):
        raise ValueError('The full original masked stock path did not execute the expected C32 arm')

    path = work / 'submission.csv'
    output = path.read_bytes()
    read_slates(output, ids)
    path.rename(work / PREDICTIONS)
    stages = {name: read(name + '_audit.json')['status']
              for name in ('aprior', 'uniq', 'npx', 'e180x') if (work / (name + '_audit.json')).is_file()}
    reference_files = ('four_reference_audit.json', 'four_inner_reference.json')
    artifacts = (PREDICTIONS, SOURCES, 'execution_receipt.json', 'v43_execution_receipt.json',
                 'c32_terminal_vt.json', *reference_files)
    seal = dict(status='sealed', arm=arm, policy=POLICY, cases=CASES, scans=CASES, no_labels=True,
                competition_submission=False, source_ref=SOURCE_REF, source_sha256=SOURCE_SHA,
                guard_scope='C32 only', engine_sha256=engine_sha, blind_manifest_sha256=BLIND_PIN,
                query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN, train_sha256=TRAIN_PIN,
                missing_ce=CASES, unknown_instrument=CASES, elapsed_s=elapsed,
                gpu=GPU, reference_scope=BLOCKED_ORIGINS, stage_status=stages,
                hashes={name: pin(name) for name in artifacts})
    print(json.dumps(dict(seal_sha256=write_json(work / SEAL, seal), **seal), allow_nan=False), flush=True)


def edit_book(book, arm):
    masks = run_path(str(HERE.parent / 'final_native_top5_production/build_koushik.py'))['masks']

    def edit(index, before, after):
        masks.set_cell(book, index, replace_once(masks.cell(book, index), before, after))

    def repair_and_capture(inner):
        source = masks.cell(inner, 32)
        token, modules = archived_literal(source, 'ENG_FILES')
        stock = modules['casmi_engine.py']
        fixed = repair_engine(stock)
        if replace_once(fixed, CE_GUARD, CE_RETURN) != stock:
            raise ValueError('Expected exactly the isolated finite CE patch')
        engine = fixed if arm == 'guarded' else stock
        compile(engine, 'casmi_engine.py', 'exec')
        if arm == 'guarded':
            modules['casmi_engine.py'] = engine
            masks.set_cell(inner, 32, replace_once(source, token, repr(modules)))
        engine_pins.update(stock=sha256(stock.encode()).hexdigest(), guarded=sha256(fixed.encode()).hexdigest())
        source = masks.cell(inner, 36)
        masks.set_cell(inner, 36, replace_once(source, 'or reference_mask.copied_spectrum(prec, x, y)):',
                                              "or reference_mask.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):"))

    engine_pins = {}
    bootstrap = masks.route_engine(book, bundle_index=4, driver_index=5, patch_inner=repair_and_capture,
                                   allow_empty_extension=True)
    setup = masks.cell(book, 1)
    begin, end = setup.index('COMP = next('), setup.index('_ids = pd.read_parquet(COMP')
    setup_panel = panel.setup_source(masks, bootstrap)
    marker = '_four_idx, = {p.resolve()'
    train_check = ("with _four_raw.open('rb') as _c32_train:\n"
                   "    _c32_training_sha = hashlib.file_digest(_c32_train, 'sha256').hexdigest()\n"
                   f"if _c32_training_sha != {TRAIN_PIN!r}:\n"
                   "    raise ValueError('Official training source bytes differ')\n")
    edit(1, setup[begin:end], replace_once(setup_panel, marker, train_check + marker))
    edit(1, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'", 'assert IS_RERUN\nRUN_PIPELINE = True')
    edit(13, "pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14'])",
         "pd.read_parquet(os.environ['PANEL_ORIGINAL_TRAIN'], columns=['inchikey14'])")
    for filename in ('train.parquet', 'test.parquet'):
        edit(14, f'Path(inp).rglob("{filename}")', f'[COMP / "{filename}"]')
    apex = mask_apex(masks, masks.cell(book, 15))
    masks.set_cell(book, 15, replace_once(apex, "glob.glob(inp + '/**/test.parquet', recursive=True)",
                                          "[str(COMP / 'test.parquet')]"))
    for index in (19, 20):
        edit(index, 'Path(inp).rglob(name)', '[COMP / name]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    for index in (21, 22):
        edit(index, 'Path(inp).rglob("train.parquet")', '[COMP / "train.parquet"]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    edit(22, 'tier_a, tier_b, info = ex_sets(train, inp, deadline)',
         "tier_a, tier_b, info = ex_sets(os.environ['PANEL_ORIGINAL_TRAIN'], inp, deadline)")
    edit(23, '    res = sub.copy(); res[\'smiles\'] = new',
         """    (Path(work) / 'c32_terminal_vt.json').write_text(json.dumps(dict(
        failures=int(bad), active=len(strat) if strat is not None else len(sub))))
    res = sub.copy(); res['smiles'] = new""")
    edit(23, "if not _vt_rerun or VT_CFG.get('LOUD'):", 'if True:')
    return engine_pins


def runtime_constants():
    names = ('CASES', 'QUERY_PIN', 'ROSTER_PIN', 'BLIND_FILE', 'BLIND_PIN', 'BLOCKED_ORIGINS', 'LABEL_REF',
             'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE', 'BLIND_REF')
    return {name: getattr(panel, name) for name in names} | dict(
        SEAL=SEAL, PREDICTIONS=PREDICTIONS, SOURCES=SOURCES, SOURCE_REF=PARENT, SOURCE_SHA=PARENT_SHA256,
        POLICY=POLICY, RESULT=RESULT, ARMS=ARMS, EXPECTED_C32_CHANGES=EXPECTED_C32_CHANGES, TRAIN_PIN=TRAIN_PIN)


def qingyu_evidence():
    mirror = json.loads((REFS / '075-casmi2022-v80-c32-ce-guard-qingyu-2026-11-30.json').read_bytes())
    trial = json.loads((REFS / '075-casmi2022-v80-c32-ce-guard-score-qingyu-2026-11-30.json').read_bytes())
    original = json.loads((REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
    predict = trial['stages']['prediction']
    result = predict['result']
    blind = original['verified_assets']['blind']
    expected = {'test.parquet': panel.QUERY_PIN, 'sample_submission.csv': panel.SAMPLE_PIN,
                panel.BLIND_FILE: panel.BLIND_PIN}
    if (original['status'] != 'VERIFIED' or blind['ref'] != panel.BLIND_REF
            or blind['manifest_sha256'] != panel.BLIND_PIN
            or {name: row['sha256'] for name, row in blind['manifest']['outputs'].items()}
            != {name: expected[name] for name in ('test.parquet', 'sample_submission.csv')}
            or mirror['mirror_status'] != 'COMPLETE' or mirror['mirror_ref'] != supply.MIRROR
            or mirror['manifest_verified_sha256'] != panel.BLIND_PIN
            or mirror['mirror_package']['ref'] != supply.MIRROR or mirror['mirror_package']['expected_outputs'] != expected
            or mirror['blind'] != dict(cases=panel.CASES, scans=panel.CASES, labels_exported=False,
                                     competition_submission=False)
            or trial['status'] != 'VERIFIED' or trial['stages']['grade']['status'] != 'VERIFIED'
            or supply.MIRROR not in trial['stages']['grade']['package']['mounts']
            or predict['ref'] != f'{public.OWNER}/{c32_guard.SLUG}/2'
            or predict['status'] != 'VERIFIED_BLIND' or predict['kaggle_status'] != 'COMPLETE'
            or result['query_sha256'] != panel.QUERY_PIN or result['roster_sha256'] != panel.ROSTER_PIN
            or result['stock_prediction_sha256'] != mirror['immutable_stock_seal_sha256']
            or result['stock_source_sha256'] != mirror['cross_owner_stock_lists_verified_sha256']
            or result['stock_parity'] is not True or result['changed_orders'] != EXPECTED_C32_CHANGES
            or result['cases'] != panel.CASES or result['recomputed'] != panel.CASES
            or result['recovered'] != panel.CASES or result['no_labels'] is not True
            or result['competition_submission'] is not False):
        raise ValueError('The exact Qingyu mirror and earlier C32 pair are not verified')
    return predict, blind['manifest']['archive']


def build_predict(original, out, arm, owner=OWNER):
    raw = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original / 'kernel-metadata.json').read_bytes()
    if (sha256(raw).hexdigest(), sha256(metadata).hexdigest()) != (PARENT_SHA256, META_SHA256):
        raise ValueError('Use the exact original author v80 source and metadata')
    book, meta = json.loads(raw), json.loads(metadata)
    engine_pins = edit_book(book, arm)
    tail = '\n\n'.join((
        '\n'.join(f'{name}={value!r}' for name, value in runtime_constants().items()),
        *(getsource(fn) for fn in (trace.roster, trace.write_json, read_slates, export_terminal)),
        f'export_terminal(ROOT, INPUT, {arm!r}, {engine_pins[arm]!r})',
    )) + '\n'
    book['cells'].append(dict(id='casmi2022-c32-terminal-archive', cell_type='code', execution_count=None,
                              metadata={}, outputs=[], source=tail.splitlines(keepends=True)))
    slug = f'{SLUG}-{arm}'
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{slug}:{index}', 'exec')
            cell.update(outputs=[], execution_count=None)
    content = serialize(book)
    if len(content) >= 1_000_000:
        raise ValueError('Kaggle notebook source exceeds the upload budget')
    pin_mounts(meta, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    meta.pop('id_no')
    meta.update(id=f'{owner}/{slug}', title=slug, is_private=True, code_file='experiment.ipynb')
    blind_ref = panel.BLIND_REF
    if owner == public.OWNER:
        qingyu_evidence()
        blind_ref = supply.MIRROR
    meta['kernel_sources'].append(blind_ref)
    return write_package(out, meta, content, dict(
        device='NvidiaTeslaT4', arm=arm, original_ref=PARENT, original_sha256=PARENT_SHA256, policy=POLICY,
        engine_sha256=engine_pins[arm], arms_engine_sha256=engine_pins, test_sha256=panel.QUERY_PIN,
        blind_ref=blind_ref, blind_manifest_sha256=panel.BLIND_PIN, sample_sha256=panel.SAMPLE_PIN,
        cases=panel.CASES, no_labels=True, outputs=[SEAL, PREDICTIONS, SOURCES]))


def summarize(rows):
    result = score_stage(rows, 'terminal')
    delta = [((1 / row['guarded_terminal'] if 0 < row['guarded_terminal'] <= 25 else 0)
              - (1 / row['stock_terminal'] if 0 < row['stock_terminal'] <= 25 else 0)) for row in rows]
    from random import Random

    sample = Random(20221130)
    draws = sorted(fsum(sample.choices(delta, k=len(delta))) / len(delta) for _ in range(4000))
    return dict(**result, paired_case_ci95=[draws[100], draws[3899]])


def verify_archived_c32(inputs, pins, stock_sources, guard_sources):
    prior = file_for(inputs, pins['prior_ref'], PRIOR_SEAL)
    prior_seal = json.loads(checked(prior, pins['prior_seal']))
    old = json.loads(checked(prior.with_name(SOURCES), pins['prior_sources']))
    if (prior_seal['query_sha256'] != QUERY_PIN or old.keys() != stock_sources.keys()
            or any(old[mid]['engine2'] != stock_sources[mid]['engine2'] for mid in old)):
        raise ValueError('The original C32 arm did not reproduce')
    return None


def verify_paired_c32(inputs, pins, stock_sources, guard_sources):
    path = file_for(inputs, pins['trial_ref'], C32_SEAL)
    seal = json.loads(checked(path, pins['trial_seal']))
    old = json.loads(checked(path.with_name(C32_ORDERS), pins['trial_orders']))
    if (seal['status'] != 'sealed' or seal['query_sha256'] != QUERY_PIN or seal['roster_sha256'] != ROSTER_PIN
            or seal['stock_prediction_sha256'] != pins['prior_seal']
            or seal['stock_source_sha256'] != pins['prior_sources'] or seal['stock_parity'] is not True
            or seal['report_sha256'] != pins['trial_orders'] or seal['changed_orders'] != EXPECTED_C32_CHANGES
            or (seal['cases'], seal['recomputed'], seal['recovered']) != (CASES, CASES, CASES)
            or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or old.keys() != stock_sources.keys()
            or any(row['stock'] != stock_sources[mid]['engine2'] or row['guarded'] != guard_sources[mid]['engine2']
                   or row['finite_logits'] != [False, True] for mid, row in old.items())):
        raise ValueError('Both exact C32 candidate orders must reproduce the previous paired trial')
    return CASES


def read_original_labels(inputs, pins):
    import csv
    from io import StringIO

    manifest = file_for(inputs, LABEL_REF, LABEL_MANIFEST)
    label_seal = json.loads(checked(manifest, LABEL_MANIFEST_PIN))
    if label_seal['cohort_roster_sha256'] != ROSTER_PIN:
        raise ValueError('The frozen original label roster differs')
    label_rows = csv.DictReader(StringIO(checked(manifest.with_name(LABEL_FILE), LABEL_PIN).decode()))
    return {row['molecule_id']: row['truth_smiles'] for row in label_rows}


def read_public_labels(inputs, pins):
    return reproduce_labels(inputs, pins['public_release'])


def grade(inputs, out, pins):
    from rdkit import RDLogger, rdBase

    def arm(name, spec):
        path = file_for(inputs, spec['ref'], SEAL)
        seal = json.loads(checked(path, spec['seal']))
        expected = (name, CASES, CASES, True, False, SOURCE_REF, SOURCE_SHA, QUERY_PIN, ROSTER_PIN, BLIND_PIN)
        if (tuple(seal[key] for key in ('arm', 'cases', 'scans', 'no_labels', 'competition_submission',
                                        'source_ref', 'source_sha256', 'query_sha256', 'roster_sha256',
                                        'blind_manifest_sha256')) != expected or seal['policy'] != POLICY
                or seal['status'] != 'sealed' or seal['missing_ce'] != CASES or seal['unknown_instrument'] != CASES
                or seal['train_sha256'] != TRAIN_PIN or not 0 < seal['elapsed_s'] <= 9 * 3600):
            raise ValueError('The arm did not run the expected isolated terminal procedure')
        hashes = seal['hashes']
        sources = json.loads(checked(path.with_name(SOURCES), hashes[SOURCES]))
        reference_name = 'four_inner_reference.json'
        reference = json.loads(checked(path.with_name(reference_name), hashes[reference_name]))
        scratch = Path(reference.pop('path'))
        if (scratch.parent != Path('/kaggle/working') or not scratch.name.startswith('external_reference_')
                or reference['error'] is not None):
            raise ValueError('Unexpected transient path or failed reference staging')
        lists = read_slates(checked(path.with_name(PREDICTIONS), hashes[PREDICTIONS]), sorted(sources))
        return seal, sources, lists, reference

    stock, guard = (arm(name, pins[name]) for name in ARMS)
    stock_seal, stock_sources, stock_lists, stock_reference = stock
    guard_seal, guard_sources, guard_lists, guard_reference = guard
    reference_audit = 'four_reference_audit.json'
    if (stock_seal['engine_sha256'] == guard_seal['engine_sha256']
            or stock_seal['hashes'][reference_audit] != guard_seal['hashes'][reference_audit]
            or stock_reference != guard_reference
            or stock_sources.keys() != guard_sources.keys() or roster(stock_sources) != ROSTER_PIN):
        raise ValueError('The two original runs did not use the same blind universe and references')
    changed_c32 = {mid for mid in stock_sources if stock_sources[mid]['engine2'] != guard_sources[mid]['engine2']}
    if len(changed_c32) != EXPECTED_C32_CHANGES:
        raise ValueError('The isolated guarded change count did not reproduce')
    guarded_matches = verify_c32(inputs, pins, stock_sources, guard_sources)

    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    witness = audit['eligible_ids']
    eligible = json.loads(checked(exposure.with_name(witness['file']), pins['eligible']))
    labels = detached_labels(inputs, pins)
    if (rdBase.rdkitVersion != '2026.03.3' or audit['status'] != 'AUDITED' or audit['cases'] != CASES
            or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or witness['sha256'] != pins['eligible'] or len(eligible) != 42 or len(set(eligible)) != 42
            or labels.keys() != stock_lists.keys() or not set(eligible) <= labels.keys()):
        raise ValueError('Expected the original audited 42-case CASMI holdout')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = []
    for mid in eligible:
        target = identify(labels[mid])
        if target is None:
            raise ValueError('Cannot normalize a detached label')
        row = {}
        for name, lists in zip(ARMS, (stock_lists, guard_lists), strict=True):
            keys = list(map(identify, lists[mid]))
            if None in keys or len(keys) != len(set(keys)):
                raise ValueError('Invalid or duplicated terminal candidate identity')
            row[f'{name}_terminal'] = keys.index(target) + 1 if target in keys else 0
        rows.append(row)
    archived_stages = {name: seal['stage_status'] for name, seal in zip(ARMS, (stock_seal, guard_seal), strict=True)}
    result = dict(status='scored', scope=POLICY, blind_cases=CASES, graded_cases=len(rows),
                  eligible_sha256=pins['eligible'], pairs={name: pins[name] for name in ARMS},
                  c32_stock_matches_previous=CASES, c32_guarded_matches_previous=guarded_matches,
                  c32_changed_orders=len(changed_c32),
                  terminal_changed_orders=sum(stock_lists[mid] != guard_lists[mid] for mid in stock_lists),
                  source_masks_and_reference_counts_match=True, reference_only_ignores_temporary_path=True,
                  terminal_stages=archived_stages,
                  terminal_stage_status_match=stock_seal['stage_status'] == guard_seal['stage_status'],
                  scores=summarize(rows), competition_submission=False, individual_rows_exported=False)
    digest = write_json(out / RESULT, result)
    print(json.dumps(dict(result_sha256=digest, **result), allow_nan=False), flush=True)


def file_for(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    return path


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'The original frozen bytes differ for {path.name}')
    return raw


def build_grade(out, stock_seal, guarded_seal, owner=OWNER, stock_ref=None, guarded_ref=None):
    for digest in (stock_seal, guarded_seal):
        if not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('Use the exact completed blind arm seals')
    receipts = trace.input_pins()
    prior = receipts['missing']
    c32 = json.loads((REFS / '075-casmi2022-v80-c32-ce-guard-score-qingyu-2026-11-30.json').read_bytes())
    if (c32['status'] != 'VERIFIED' or c32['stages']['prediction']['result']['changed_orders'] != EXPECTED_C32_CHANGES
            or c32['stages']['prediction']['result']['stock_source_sha256'] != prior['files'][SOURCES]):
        raise ValueError('Expected the independently verified C32 trial')
    pins = {name: receipts[name] for name in ('exposure_ref', 'exposure', 'eligible')}
    pins.update(prior_ref=prior['ref'], prior_seal=prior['seal'], prior_sources=prior['files'][SOURCES])
    for name, ref, digest in zip(ARMS, (stock_ref, guarded_ref), (stock_seal, guarded_seal), strict=True):
        ref = ref or f'{owner}/{SLUG}-{name}/1'
        if not re.fullmatch(rf'{re.escape(owner)}/{SLUG}-{name}(?:-[a-z0-9]+)*/[1-9][0-9]*', ref):
            raise ValueError(f'Use a versioned {name} run of this experiment from the scoring account')
        pins[name] = dict(ref=ref, seal=digest)
    values = runtime_constants() | dict(PRIOR_SEAL=panel.BLIND_SEAL)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    scorer = getsource(trace.score_stage).replace('missing', 'stock').replace('measured', 'guarded')
    inputs = [pins['prior_ref'], panel.LABEL_REF]
    from_source = (verify_archived_c32, read_original_labels)
    public_parser = ''
    if owner == public.OWNER:
        predict, archive = qingyu_evidence()
        staging = json.loads((REFS / '075-casmi2022-msbuddy-public-grade-asset-2026-11-30.json').read_bytes())
        if staging['status'] != 'VERIFIED' or staging['ref'] != public.PUBLIC_REF or staging['expected_archive'] != archive:
            raise ValueError('Expected the verified official public CASMI archive on Qingyu')
        pins.update(trial_ref=predict['ref'], trial_seal=predict['seal_sha256'],
                    trial_orders=predict['result']['report_sha256'], public_release=archive)
        values.update(C32_SEAL=c32_guard.SEAL, C32_ORDERS=c32_guard.REPORT, PUBLIC_REF=public.PUBLIC_REF,
                      PUBLIC_SEAL=public.PUBLIC_SEAL, MIRROR=supply.MIRROR)
        inputs = [pins['trial_ref'], public.PUBLIC_REF, supply.MIRROR]
        from_source = (verify_paired_c32, read_public_labels, public.acquisition_key, public.reproduce_labels)
        public_parser = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0]
        public_parser += '\npublic_roster=roster'
    code = '\n\n'.join((
        public_parser,
        'from hashlib import sha256\nimport json, subprocess, sys\nfrom pathlib import Path\n'
        'from functools import lru_cache\nfrom collections import Counter\nfrom math import fsum\n'
        'inputs = Path("/kaggle/input"); out = Path("/kaggle/working")',
        '\n'.join(f'{key}={value!r}' for key, value in values.items()), common['METRIC_BOOTSTRAP'],
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        scorer, *(getsource(fn) for fn in (trace.roster, trace.write_json, file_for, checked, read_slates, summarize,
                                             *from_source, grade)),
        f'verify_c32 = {from_source[0].__name__}\ndetached_labels = {from_source[1].__name__}',
        f'grade(inputs, out, {pins!r})',
    )) + '\n'
    compile(code, 'casmi2022-detached-terminal-grade', 'exec')
    slug = f'{SLUG}-score'
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'],
                kernel_sources=[pins[name]['ref'] for name in ARMS] + inputs + [pins['exposure_ref']])
    return write_package(out, meta, code.encode(), dict(device='CPU', pins=pins, output=RESULT, no_individual_export=True))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    predict = modes.add_parser('predict')
    predict.add_argument('--original', type=Path, required=True)
    predict.add_argument('--arm', choices=ARMS, required=True)
    predict.add_argument('--out', type=Path, required=True)
    predict.add_argument('--owner', choices=(OWNER, public.OWNER), default=OWNER)
    score = modes.add_parser('score')
    score.add_argument('--stock-seal', required=True)
    score.add_argument('--guarded-seal', required=True)
    score.add_argument('--stock-ref')
    score.add_argument('--guarded-ref')
    score.add_argument('--out', type=Path, required=True)
    score.add_argument('--owner', choices=(OWNER, public.OWNER), default=OWNER)
    args = vars(cli.parse_args())
    build = build_predict if args.pop('mode') == 'predict' else build_grade
    print(json.dumps(build(**args), ensure_ascii=False, allow_nan=False))
