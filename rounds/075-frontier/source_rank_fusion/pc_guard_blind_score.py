"""Package independent scoring of the RIKEN FT original-rank qualification lock."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import zlib

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-pc-guard-blind-score'
BLIND_SLUG = 'enveda-075-riken-pc-guard-v80-archive'
V80_SHA = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
AUDIT_REF = 'jiyujia/enveda-075-riken-pc-guard-identity-audit/2'
AUDIT_SHA = '83fd357706a8554a53ef79d22f07ae66e6eef641bc2eff387d6e92934ce0eefa'
AUDIT_SEAL = 'pc_guard_identity_audit.json'
BRIDGE_SEAL = 'acquisition_bridge_seal.json'
BLIND_SEAL = 'pc_guard_blind_seal.json'
BLIND_FILE = 'pc_guard_blind_predictions.json'
ARCHIVE = 'pc_guard_gpu_archive.json'
ANONYMOUS = 'riken_pc_guard_queries.parquet'
ROSTER = 'riken_pc_guard_roster.json'
STOCK = 'koushik_stock.csv'
C41 = 'e004_candidate_inputs.json'
APEX = 'pc_guard_apex_provenance.json'
ACTIONS = 'pc_guard_blind_actions.json'
LIBRARY = 'frozen_candidate_evidence.parquet'
PRE_APEX = 'submission_pre_apex_extlib.csv'
POST_APEX = 'pc_guard_post_apex.csv'
ARMS = ('stock', 'joint', 'locked', 'unguarded')
RESULT = 'pc_guard_blind_result.json'
ROWS = 'pc_guard_blind_score_rows.csv'
FRAMES = {STOCK, C41, APEX, ACTIONS, LIBRARY, PRE_APEX, POST_APEX, BLIND_FILE, BRIDGE_SEAL,
          'pc_guard_pre_uniq.csv', 'pc_guard_pre_npx.csv', 'pc_guard_pre_e180x.csv', 'submission_before_vt.csv',
          'vt_lists.json', 'pc_guard_vt_route.json', 'execution_receipt.json', 'v43_execution_receipt.json',
          'e004_verification.json', 'apex_extlib_audit.json'}


def checked_json(path, pin):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError(f'Duplicate JSON key in the frozen {path.name}')
        return obj

    return json.loads(checked(path, pin).read_bytes(), object_pairs_hook=unique)


def read_roster(query_ref, query_pin, expected, bridge_ref, bridge_pin):
    from collections import Counter
    import pyarrow.parquet as pq

    audit_path = mounted(AUDIT_SEAL, AUDIT_REF.split('/')[1])
    audit = checked_json(audit_path, AUDIT_SHA)
    if (audit['status'] != 'AUDITED' or (audit['cases'], audit['scans']) != (80, 212)
            or audit['audited_80_official_id_overlaps'] or audit['audited_generic_scaffold_overlaps']
            or audit['development'] != {'np60': 60, 'mb110': 110, 'e18057': 57}
            or audit['source_query_seal_sha256'] != query_pin):
        raise ValueError('The audited panel differs from the frozen RIKEN blind design')
    query_path = mounted(QUERY_SEAL, query_ref.split('/')[1])
    query_seal = checked_json(query_path, query_pin)
    if (query_seal['query_sha256'] != audit['source_sha256']
            or (query_seal['cases'], query_seal['spectra']) != (COHORT_SIZE, SCAN_COUNT)):
        raise ValueError('The original 619-case spectrum reference is different')
    pins = audit['output_sha256']
    meta = checked_json(audit_path.with_name(ROSTER), pins[ROSTER])
    panel = meta['roster']
    if (len(panel) != 80 or len({v['scaffold_sha256'] for v in panel.values()}) != 80
            or Counter(v['surrogate_reference_stratum'] for v in panel.values()) != {'weak': 64, 'strong': 16}
            or meta['query_sha256'] != pins[ANONYMOUS]):
        raise ValueError('Invalid anonymous evaluation roster')
    released = pq.read_table(checked(audit_path.with_name(ANONYMOUS), pins[ANONYMOUS])).to_pylist()
    bridge_path = mounted(BRIDGE_SEAL, bridge_ref.split('/')[1])
    bridge = checked_json(bridge_path, bridge_pin)
    bridge_output = bridge['output_sha256']
    if (bridge['status'] != 'BRIDGED' or bridge['identity_audit'] != AUDIT_REF
            or bridge['identity_audit_sha256'] != AUDIT_SHA or bridge['audited_queries_sha256'] != pins[ANONYMOUS]
            or bridge['source_query_sha256'] != audit['source_sha256'] or (bridge['cases'], bridge['scans']) != (80, 212)
            or bridge_output['sample_submission.csv'] != pins['sample_submission.csv']):
        raise ValueError('The bridged spectra belong to a different 80-case roster')
    bridged = pq.read_table(checked(bridge_path.with_name('test.parquet'), bridge_output['test.parquet']))
    if bridged.select(COLUMNS).to_pylist() != released:
        raise ValueError('The bridge changed physical peaks, adducts, or query order')

    grouped, labels, scaffolds, _ = roster(expected)
    original = pq.read_table(checked(query_path.with_name(QUERY_FILE), audit['source_sha256']))
    physical = list(query_rows(grouped))
    selected = [r for r in physical if r['molecule_id'] in panel and r['adduct'] == '[M+H]+']
    if (len(selected) != 212 or {r['molecule_id'] for r in selected} != panel.keys()
            or physical != original.to_pylist() or selected != released
            or any(sha256(scaffolds[mid].encode()).hexdigest() != row['scaffold_sha256']
                   for mid, row in panel.items())):
        raise ValueError('Reconstructed raw truth does not reproduce the anonymous spectra and scaffolds')
    return panel, labels, bridge_output['test.parquet'], pins[ANONYMOUS]


def archived_rankings(path, panel):
    import csv

    with path.open(newline='') as handle:
        table = csv.DictReader(handle)
        if table.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError(f'Unexpected native stage schema in {path.name}')
        rows = list(table)
    slates = {row['molecule_id']: row['smiles'].split(';') for row in rows}
    if len(slates) != len(rows) or slates.keys() != panel.keys() or any(not v[0] for v in slates.values()):
        raise ValueError(f'Native stage has an incomplete roster in {path.name}')
    return slates


def read_predictions(blind_ref, blind_pin, bridge_pin, query_sha, audited_query_sha, panel):
    import math
    import re
    import pandas as pd

    path = mounted(BLIND_SEAL, blind_ref.split('/')[1])
    seal = checked_json(path, blind_pin)
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (80, 212)
            or seal['identity_audit_sha256'] != AUDIT_SHA or seal['bridge_sha256'] != bridge_pin
            or seal['new_model_requests'] != 0 or seal['stock_last'] is not True
            or seal['query_sha256'] != query_sha or seal['audited_queries_sha256'] != audited_query_sha):
        raise ValueError('The prediction seal does not match the audited anonymous query bytes')
    gpu = checked_json(path.with_name(ARCHIVE), seal['gpu_archive_sha256'])
    hashes = gpu['hashes']
    if (gpu['status'] != 'sealed' or (gpu['cases'], gpu['scans']) != (80, 212) or 'Tesla T4' not in gpu['device']
            or gpu['query_sha256'] != query_sha or gpu['identity_audit_sha256'] != AUDIT_SHA
            or gpu['source_sha256'] != V80_SHA or not FRAMES <= hashes.keys() or hashes[BRIDGE_SEAL] != bridge_pin
            or hashes[BLIND_FILE] != seal['predictions_sha256']):
        raise ValueError('The GPU archive has not sealed all original stages')
    for name, pin in hashes.items():
        if Path(name).name != name or not re.fullmatch(r'[a-f0-9]{64}', pin):
            raise ValueError(f'Invalid archived filename or digest: {name}')
        checked(path.with_name(name), pin)
    engine = checked_json(path.with_name('v43_execution_receipt.json'), hashes['v43_execution_receipt.json'])
    if (engine['processed_test']['sha256'] != query_sha or not engine['scoring_rerun']
            or len(engine['processed_ids']) != len(panel) or set(engine['processed_ids']) != panel.keys()
            or engine['placeholder_rows'] or engine['main_errors']):
        raise ValueError('The native GPU archive did not fully process the anonymous bridge input')

    stock = archived_rankings(path.with_name(STOCK), panel)
    before_apex = archived_rankings(path.with_name(PRE_APEX), panel)
    after_apex = archived_rankings(path.with_name(POST_APEX), panel)
    apex = checked_json(path.with_name(APEX), hashes[APEX])
    observed = apex['observed']
    verified = apex['verified_both_sources']
    if (type(verified) is not bool or not observed.keys() <= panel.keys()
            or (not verified and observed)
            or (verified and sum(observed.values()) != apex['original_audit']['promoted'])
            or any(type(flag) is not bool or flag != (before_apex[mid][0] != after_apex[mid][0])
                   for mid, flag in observed.items())):
        raise ValueError('The archive cannot reproduce observed APEX promotions')
    c41 = checked_json(path.with_name(C41), hashes[C41])['pubchem']
    actions = checked_json(path.with_name(ACTIONS), hashes[ACTIONS])
    predictions = checked_json(path.with_name(BLIND_FILE), seal['predictions_sha256'])
    if any(table.keys() != panel.keys() for table in (predictions, c41, actions)):
        raise ValueError('Blind predictions and physical PubChem source have different query IDs')
    vt_scores = checked_json(path.with_name('vt_lists.json'), hashes['vt_lists.json'])
    if not isinstance(vt_scores, dict) or not vt_scores.keys() <= panel.keys():
        raise ValueError('Native VT evidence contains foreign query IDs or an invalid roster')

    evidence = pd.read_parquet(path.with_name(LIBRARY), columns=['molecule_id', 'library_max'])
    maxima = evidence.groupby('molecule_id').library_max.max().to_dict()
    if not maxima.keys() <= panel.keys():
        raise ValueError('Native library evidence contains foreign query IDs')
    stages_applied = gpu['stage_status']['npx'] == gpu['stage_status']['e180x'] == 'applied'
    for mid, action in actions.items():
        strength = maxima.get(mid)
        if strength is not None and not math.isfinite(strength):
            strength = None
        actionable = bool(observed.get(mid) is False and strength is not None and strength < .825)
        complete = stages_applied and vt_scores.get(mid) is not None
        eligible = actionable and complete
        if (action['apex_promotion'] is not observed.get(mid) or action['library_max'] != strength
                or action['guarded_no_apex_weak'] is not actionable or action['complete_stages'] is not complete
                or predictions[mid]['protected'] is not (not eligible) or predictions[mid]['eligible'] is not eligible):
            raise ValueError(f'Incorrect native APEX, library, or completed-stage guard evidence for {mid}')
    return seal, stock, c41, predictions


def checked_slate(slate, identify, mid):
    if (not isinstance(slate, list) or not 1 <= len(slate) <= 25
            or any(not isinstance(smiles, str) or not smiles or smiles != smiles.strip() for smiles in slate)):
        raise ValueError(f'Invalid 1–25 native candidate slate for {mid}')
    keys = list(map(identify, slate))
    if None in keys or len(set(keys)) != len(keys):
        raise ValueError(f'Invalid or repeated official candidate identity for {mid}')
    return keys


def score_case(mid, case, native_stock, physical, roster, truth, identify):
    if case['stock'] != native_stock or len(case['joint']) != len(native_stock):
        raise ValueError(f'Blind control is not the literal archived stock for {mid}')
    if case['protected'] and (case['eligible'] or case['joint'] != case['stock']):
        raise ValueError(f'The guarded joint arm changed a protected stock ranking for {mid}')
    keys = {arm: checked_slate(case[arm], identify, mid) for arm in ARMS}
    if not isinstance(physical, list) or any(not isinstance(s, str) for s in physical):
        raise ValueError(f'Invalid physical PubChem list for {mid}')
    candidate = next((s for s in physical[:25] if identify(s) is not None), None)
    if case['challenger'] != candidate:
        raise ValueError(f'Challenger differs from the first native C41 identity for {mid}')
    nominee = identify(candidate) if candidate is not None else None
    stock_near = nominee is not None and nominee in keys['stock'][1:5]
    expected_free, free_slot = swap(case['joint'], nominee if case['eligible'] else None, identify)
    expected_locked, locked_slot = swap(case['joint'], nominee if case['eligible'] and stock_near else None, identify)
    if case['locked'] != expected_locked or case['unguarded'] != expected_free:
        raise ValueError(f'A PC arm changed membership, altered another position, or violated the stock lock for {mid}')

    def rank(sequence):
        for index, (key, formula) in enumerate(sequence, 1):
            if f"{key}|{','.join(f'{atom}{count}' for atom, count in formula)}" == truth:
                return index
        return 0

    return dict(molecule_id=mid, scaffold=roster['scaffold_sha256'],
                surrogate_reference_stratum=roster['surrogate_reference_stratum'],
                protected=case['protected'], eligible=case['eligible'],
                joint_changed=case['joint'] != case['stock'], stock_near=stock_near,
                locked_swap_slot=locked_slot, unlocked_swap_slot=free_slot,
                **{arm: rank(keys[arm]) for arm in ARMS})


def summarize(rows):
    if not rows:
        return dict(cases=0, scaffold_groups=0, relative_to_stock=None, incremental_over_joint=None,
                    stock_lock_vs_unguarded=None)
    return dict(cases=len(rows), scaffold_groups=len({r['scaffold'] for r in rows}),
                relative_to_stock={arm: summary(rows, arm, 'stock') for arm in ARMS},
                incremental_over_joint={arm: summary(rows, arm, 'joint') for arm in ('locked', 'unguarded')},
                stock_lock_vs_unguarded=summary(rows, 'locked', 'unguarded'))


def grade(out, options):
    import csv
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    blind_ref, blind_pin = options['blind_ref'], options['blind_pin']
    bridge_pin = options['bridge_pin']
    panel, labels, query_sha, audited_query_sha = read_roster(
        options['query_ref'], options['query_pin'], options['expected'], options['bridge_ref'], bridge_pin)
    seal, stock, c41, predictions = read_predictions(
        blind_ref, blind_pin, bridge_pin, query_sha, audited_query_sha, panel)
    identity = identity_function()
    rows = [score_case(mid, predictions[mid], stock[mid], c41.get(mid, {}).get('pc', []),
                       panel[mid], labels[mid][0], identity) for mid in sorted(panel)]
    subsets = dict(all=rows, actually_protected=[r for r in rows if r['protected']],
                   eligible=[r for r in rows if r['eligible']],
                   joint_changed=[r for r in rows if r['joint_changed']],
                   locked_changed=[r for r in rows if r['locked_swap_slot']],
                   unlocked_changed=[r for r in rows if r['unlocked_swap_slot']],
                   lock_disagreement=[r for r in rows if r['unlocked_swap_slot'] != r['locked_swap_slot']])

    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(
        status='scored', blind_ref=blind_ref, blind_seal_sha256=blind_pin, bridge_sha256=bridge_pin,
        identity_audit_sha256=AUDIT_SHA, gpu_archive_sha256=seal['gpu_archive_sha256'],
        predictions_sha256=seal['predictions_sha256'], query_sha256=query_sha, audited_queries_sha256=audited_query_sha,
        rows_sha256=digest(table), metrics={name: summarize(data) for name, data in subsets.items()},
        scope='Cross-acquisition transfer on 80 scaffold-distinct RIKEN FT compounds from competition training references. '
              'Official identities reconstructed independently after arm sealing. Pretraining exposure is unresolved.'))


def build(out, blind_ref, blind_pin):
    if not re.fullmatch(rf'jiyujia/{BLIND_SLUG}/[1-9]\d*', blind_ref):
        raise ValueError('Require the exact private jiyujia blind prediction version')
    if not re.fullmatch(r'[a-f0-9]{64}', blind_pin):
        raise ValueError('Require the exact published blind prediction seal digest')
    audit = json.loads((REFS / '075-riken-pc-guard-identity-audit-2026-11-29.json').read_bytes())
    bridge = json.loads((REFS / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    if (audit['status'] != 'AUDITED' or audit['kernel'] != AUDIT_REF or audit['audit_sha256'] != AUDIT_SHA
            or bridge['status'] != 'BRIDGED' or bridge['seal']['identity_audit_sha256'] != AUDIT_SHA):
        raise ValueError('The identity audit and acquisition bridge must both be sealed')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fp = run_path(str(SUPPORT / 'riken_fp_uniq.py'))
    query_receipt = json.loads((REFS / '075-riken-fp-uniq-2026-11-28.json').read_bytes())
    history = json.loads((REFS / '075-riken-library-replication-2026-11-28.json').read_bytes())['result']
    options = dict(blind_ref=blind_ref, blind_pin=blind_pin, bridge_ref=bridge['kernel'],
                   bridge_pin=bridge['seal_sha256'], query_ref=query_receipt['freeze'],
                   query_pin=query_receipt['query_seal_sha256'],
                   expected=dict(family=history['query_instrument'], availability=history['availability']))
    with TemporaryDirectory(prefix='riken-pc-guard-score-source-') as tmp:
        path = Path(tmp) / 'frozen'
        if fp['build'](path, 'freeze') != query_receipt['freeze_runtime_sha256']:
            raise ValueError('The frozen RIKEN raw truth reconstruction source changed')
        tree = ast.parse((path / 'run.py').read_text())
        bundled, = (node for node in ast.walk(tree) if isinstance(node, ast.Dict)
                    and any(getattr(k, 'value', None) == 'riken_cohort.py' for k in node.keys))
        blob, pin = ast.literal_eval(bundled)['riken_cohort.py']
    if sha256(zlib.decompress(base64.b64decode(blob))).hexdigest() != pin:
        raise ValueError('Frozen RIKEN reconstruction module was altered')
    fp_names = ('RIKEN_REF', 'RIKEN_FILE', 'RIKEN_PIN', 'TRAIN_PIN', 'COMPETITION', 'QUERY_FILE', 'QUERY_SEAL',
                'COHORT_SIZE', 'SCAN_COUNT', 'COLUMNS')
    score_names = ('V80_SHA', 'AUDIT_REF', 'AUDIT_SHA', 'AUDIT_SEAL', 'BRIDGE_SEAL', 'BLIND_SEAL', 'BLIND_FILE',
                   'ARCHIVE', 'ANONYMOUS', 'ROSTER', 'STOCK', 'C41', 'APEX', 'ACTIONS', 'LIBRARY',
                   'PRE_APEX', 'POST_APEX', 'ARMS', 'RESULT', 'ROWS')
    routine = ('checked_json', 'read_roster', 'archived_rankings', 'read_predictions', 'checked_slate',
               'score_case', 'summarize', 'grade')
    runtime = '\n\n'.join((
        '''import base64,json,os,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4' ''',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={fp[name]!r}' for name in fp_names),
        '\n'.join(f'{name}={globals()[name]!r}' for name in score_names),
        f'FRAMES=set({sorted(FRAMES)!r})',
        functions(SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json', 'roster', 'query_rows')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'pc_near_factorial.py', ('swap',)),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(Path(__file__), routine),
        f'''with tempfile.TemporaryDirectory(prefix='riken-pc-guard-score-') as directory:
    raw=zlib.decompress(base64.b64decode({blob!r}))
    if sha256(raw).hexdigest()!={pin!r}:
        raise ValueError('Unexpected RIKEN reconstruction source')
    Path(directory,'riken_cohort.py').write_bytes(raw)
    sys.path.insert(0,directory)
    grade(out,{options!r})''',
    ))
    compile(runtime, SLUG, 'exec')
    sources = [blind_ref, AUDIT_REF, options['bridge_ref'], options['query_ref'], fp['RIKEN_REF']]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[fp['COMPETITION']], dataset_sources=[common['WHEEL']], kernel_sources=sources)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), sources=sources,
                blind_seal_sha256=blind_pin, bridge_sha256=options['bridge_pin'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-ref', required=True)
    cli.add_argument('--blind-pin', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
