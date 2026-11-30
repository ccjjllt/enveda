"""Score the sealed E18096 native stages and fixed terminal supplements on Kaggle CPU."""

import argparse
from base64 import b85encode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from zlib import compress

import e18096_v80_c34_formula_supply as standalone
import e18096_v80_source_held_archive as source
from e18096_v80_c34_formula_supply import graft_tail
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import timstof_np_v2_e18096 as panel


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
NATIVE_OWNERS = ('jiyujia', 'ccjjllt')
SLUG = 'enveda-075-e18096-v80-native-stage-score'
RELAY_SLUG = 'enveda-075-e18096-v80-native-stage-relay'
ARCHIVE_SEAL = 'pc_guard_blind_seal.json'
GPU_MANIFEST = 'pc_guard_gpu_archive.json'
RESULT = 'e18096_v80_native_stage_score.json'
ROWS = 'e18096_v80_native_stage_ranks.csv'
LEDGER = 'e18096_v80_native_stage_ledger.json'
LEDGER_SEAL = 'e18096_v80_native_stage_ledger_seal.json'
REQUIRED = ('pc_lists.json', 'e004_candidate_inputs.json', 'baseline_submission.csv', 'koushik_stock.csv')
PRE_VT = 'submission_before_vt.csv'
CASES, SCANS = standalone.CASES, standalone.SCANS
POLICY = (
    'Detached score of original native C34, C41, C45, pre-VT when archived, and terminal slates. '
    'Keep the first 20 terminal slots and original width. Independently insert only previously absent '
    'identities from native C34 or native C41 in their original donor order. No auxiliary scores are used. '
    'Compute official identities and per-query reciprocal ranks after the blinded archive is sealed.'
)


def stage_report(rows, order, paired_c34):
    transitions = dict(zip(order[1:], order[:-1], strict=True))
    transitions.update(terminal_C34_keep20='terminal', terminal_C41_keep20='terminal')
    stage_metrics = {stage: summary(rows, stage, stage) for stage in order}
    moves = {f'{prior}_to_{stage}': summary(rows, stage, prior) for stage, prior in transitions.items()}
    if paired_c34:
        stage_metrics['standalone_C34'] = summary(rows, 'standalone_C34', 'standalone_C34')
        moves['standalone_C34_to_native_C34'] = summary(rows, 'C34', 'standalone_C34')
    traces = Counter(''.join('1' if row[stage] else '0' for stage in ('C34', 'C41', 'terminal')) for row in rows)
    moves['C41_to_terminal'] = summary(rows, 'terminal', 'C41')
    moves['C34_to_terminal'] = summary(rows, 'terminal', 'C34')
    return dict(cases=len(rows), stage_metrics=stage_metrics, transitions=moves,
                fixed_C34_C41_terminal_membership=dict(sorted(traces.items())),
                original_C34_C41_identical_members=sum(row['same_C34_C41_members'] for row in rows),
                supplement_actions={stage: sum(bool(row[stage + '_insertions']) for row in rows)
                                    for stage in ('terminal_C34_keep20', 'terminal_C41_keep20')})


def read_archived_slates(archive):
    location = mounted(archive['ref'].split('/')[1], ARCHIVE_SEAL)
    seal = checked(location, archive['seal_sha256'])
    gpu = checked(location.with_name(GPU_MANIFEST), archive['gpu_archive_sha256'])
    verified = ('sealed', CASES, SCANS, archive['query_sha256'])
    if (any((item['status'], item['cases'], item['scans'], item['query_sha256']) != verified for item in (seal, gpu))
            or seal['bridge_sha256'] != archive['bridge_sha256'] or seal['identity_audit_sha256'] != archive['qualification_sha256']
            or seal['audited_queries_sha256'] != archive['qualification_rows_sha256']
            or gpu['identity_audit_sha256'] != archive['qualification_sha256']
            or seal['gpu_archive_sha256'] != archive['gpu_archive_sha256']
            or gpu['source_sha256'] != archive['source_sha256'] or 'Tesla T4' not in gpu['device']
            or seal['stock_last'] is not True or seal['new_model_requests'] != 0
            or gpu['hashes'] != archive['stage_files'] or gpu['stage_status'] != archive['stage_status']
            or not set(REQUIRED) <= gpu['hashes'].keys()):
        raise ValueError('The archive is not the exact sealed native E18096 replay')

    def archived_json(name):
        return checked(location.with_name(name), gpu['hashes'][name])

    def archived_csv(name):
        return rankings(payload(location.with_name(name), gpu['hashes'][name]))

    c34 = archived_json('pc_lists.json')
    c41 = archived_json('e004_candidate_inputs.json')['pubchem']
    slates = dict(C34={mid: row['pc'] for mid, row in c34.items()},
                  C41={mid: row['pc'] for mid, row in c41.items()},
                  C45=archived_csv('baseline_submission.csv'))
    if PRE_VT in gpu['hashes']:
        slates['pre_VT'] = archived_csv(PRE_VT)
    slates['terminal'] = archived_csv('koushik_stock.csv')
    return slates


def identity_digest(identity):
    return sha256(json.dumps(identity, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def hashed_slates(slates, identify):
    by_stage = {}
    for stage, entries in slates.items():
        hashed = {}
        for mid, slate in entries.items():
            if (not isinstance(slate, list) or len(slate) > 25
                    or any(not isinstance(smiles, str) or not smiles for smiles in slate)):
                raise ValueError(f'Invalid archived rank budget in {stage} at {mid}')
            hashed[mid] = [None if key is None else identity_digest(key) for key in map(identify, slate)]
        by_stage[stage] = hashed
    return by_stage


def validate_ledger(ledger, archive):
    order = ['C34', 'C41', 'C45'] + (['pre_VT'] if PRE_VT in archive['stage_files'] else []) + ['terminal']
    ids = {f'E96_{number:04d}' for number in range(1, CASES + 1)}
    if list(ledger) != order:
        raise ValueError('Ledger stages differ from the sealed native archive')
    for stage, entries in ledger.items():
        if entries.keys() != ids or any(not isinstance(row, list) or len(row) > 25
                or (not row and stage in {'C45', 'pre_VT', 'terminal'})
                or any(value is not None and (not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value))
                       for value in row) for row in entries.values()):
            raise ValueError('Ledger contains an invalid cohort, candidate budget or non-hashed identity')


def relay(archive):
    slates = hashed_slates(read_archived_slates(archive), identity_function())
    validate_ledger(slates, archive)
    ledger_pin = emit(out / LEDGER, slates)
    emit(out / LEDGER_SEAL, dict(status='sealed', cases=CASES, scans=SCANS, archive_ref=archive['ref'],
                                archive_seal_sha256=archive['seal_sha256'], gpu_archive_sha256=archive['gpu_archive_sha256'],
                                ledger_sha256=ledger_pin, no_labels=True, competition_submission=False))
    print(json.dumps(dict(cases=CASES, stages=list(slates), ledger_sha256=ledger_pin)), flush=True)


def read_ledger(raw_seal, raw_ledger, archive):
    seal = json.loads(raw_seal)
    if ((seal['status'], seal['cases'], seal['scans'], seal['archive_ref'], seal['archive_seal_sha256'],
         seal['gpu_archive_sha256'], seal['ledger_sha256'], seal['no_labels'], seal['competition_submission']) != (
            'sealed', CASES, SCANS, archive['ref'], archive['seal_sha256'], archive['gpu_archive_sha256'],
            sha256(raw_ledger).hexdigest(), True, False)):
        raise ValueError('The hash-only ledger does not match the exact detached archive')
    ledger = json.loads(raw_ledger)
    validate_ledger(ledger, archive)
    return ledger


def score(archive, standalone_ref, relay_inputs):
    groups, _, truth, audit = load_partition()
    if (len(truth) != CASES or audit['source_hashes'] != archive['label_inputs'] or audit['excluded']
            or audit['both_scaffold_disjoint'] != 7 or audit['prior_scaffold_disjoint'] != 74
            or truth.keys() != groups.keys() or sum(map(len, groups.values())) != SCANS):
        raise ValueError('The existing score-only qualification no longer reproduces')
    identify = identity_function()
    if relay_inputs:
        raw_seal, raw_ledger = (decompress(b85decode(value)) for value in relay_inputs['blobs'])
        if (sha256(raw_seal).hexdigest(), sha256(raw_ledger).hexdigest()) != (
                relay_inputs['seal_sha256'], relay_inputs['ledger_sha256']):
            raise ValueError('Embedded relay bytes differ from their observed exact pins')
        slates = read_ledger(raw_seal, raw_ledger, archive)
    else:
        slates = hashed_slates(read_archived_slates(archive), identify)
        validate_ledger(slates, archive)
    order = tuple(slates)
    if standalone_ref:
        standalone_path = mounted(standalone_ref['ref'].split('/')[1], STANDALONE_SEAL)
        proof = checked(standalone_path, standalone_ref['seal_sha256'])
        inputs = proof['inputs']
        if ((proof['status'], proof['cases'], proof['scans'], proof['no_labels'], proof['competition_submission'])
                != ('sealed', CASES, SCANS, True, False)
                or inputs['qualification_seal'] != archive['qualification_sha256']
                or inputs['qualification_data'] != archive['qualification_rows_sha256']
                or proof['output_sha256'] != standalone_ref['output_sha256']):
            raise ValueError('Standalone C34 did not use the same immutable qualified cohort')
        stock = checked(standalone_path.with_name(STANDALONE_OFFERS), proof['output_sha256'])
        slates.update(hashed_slates({'standalone_C34': {mid: row['stock'] for mid, row in stock.items()}}, identify))
    if any(stage.keys() != truth.keys() for stage in slates.values()):
        raise ValueError('At least one archived slate differs from the exact 96-query roster')

    rows = []
    audit_counts = {name: Counter() for name in slates}
    for mid, label in truth.items():
        row = dict(molecule_id=mid, scaffold=label['scaffold'] or mid,
                   scaffold_disjoint=label['train_scaffold_disjoint'] and label['prior_scaffold_disjoint'])
        target = identity_digest(label['identity'])
        normalized = {stage: entries[mid] for stage, entries in slates.items()}
        for stage, keys in normalized.items():
            audit_counts[stage]['unresolved_slots'] += keys.count(None)
            known = [key for key in keys if key is not None]
            audit_counts[stage]['repeated_identities'] += len(known) - len(set(known))
            row[stage] = next((rank for rank, key in enumerate(keys, 1) if key == target), 0)
        terminal = normalized['terminal']
        for donor in ('C34', 'C41'):
            name = f'terminal_{donor}_keep20'
            candidate = graft_tail(terminal, [key for key in normalized[donor] if key is not None], 20)
            row[name] = next((rank for rank, key in enumerate(candidate, 1) if key == target), 0)
            row[name + '_insertions'] = len(set(candidate) - set(terminal))
        row['same_C34_C41_members'] = Counter(normalized['C34']) == Counter(normalized['C41'])
        rows.append(row)

    fields = [field for field in rows[0] if field != 'scaffold']
    ranks = out / ROWS
    with ranks.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=CASES, scans=SCANS, competition_submission=False, new_model_requests=0,
                  policy=POLICY, archive=archive, standalone=standalone_ref, stage_files=archive['stage_files'],
                  relay={name: value for name, value in relay_inputs.items() if name != 'blobs'} if relay_inputs else None,
                  normalized_candidate_audit=audit_counts, source_stage_status=archive['stage_status'],
                  rows_sha256=digest(ranks), groups={
                      'all': stage_report(rows, order, bool(standalone_ref)),
                      'both_scaffold_disjoint': stage_report([r for r in rows if r['scaffold_disjoint']], order, bool(standalone_ref)),
                  })
    emit(out / RESULT, result)
    print(json.dumps(dict(cases=CASES, scans=SCANS,
                          transitions={key: val['delta_mrr25'] for key, val in result['groups']['all']['transitions'].items()})), flush=True)


def verified_inputs(with_standalone):
    native = json.loads((REFERENCES / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
    coverage = json.loads((REFERENCES / '075-e18096-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    checkpoint = native['stages']['archive']
    bridge = native['stages']['bridge']
    if (checkpoint['status'] != 'VERIFIED' or bridge['status'] != 'VERIFIED'
            or checkpoint['ref'] not in {f'{owner}/{source.ARCHIVE}/1' for owner in NATIVE_OWNERS}
            or checkpoint['package']['ref'] != checkpoint['ref']
            or checkpoint['package']['labels_mounted'] or checkpoint['package']['competition_submission']
            or bridge['seal']['labels_exported'] or bridge['seal']['source_holdout'] != list(source.SOURCE_MASK)
            or checkpoint['package']['source_sha256'] != source.BASE_SHA or coverage['status'] != 'VERIFIED'):
        raise ValueError('An immutable, original label-free E18096 archive is required')
    base = checkpoint['package']
    qualification = source.qualification_pins()
    labels = coverage['stages']['grade']['result']['audit']['source_hashes']
    archive = dict(ref=checkpoint['ref'], seal_sha256=checkpoint['seal_sha256'],
                   gpu_archive_sha256=checkpoint['gpu_archive_sha256'], query_sha256=base['query_sha256'],
                   bridge_sha256=bridge['seal_sha256'], qualification_sha256=qualification['qualification_seal'],
                   qualification_rows_sha256=qualification['qualification_rows'], source_sha256=base['source_sha256'],
                   label_inputs=labels, stage_files=checkpoint['gpu_archive']['hashes'],
                   stage_status=checkpoint['gpu_archive']['stage_status'])
    prior = coverage['stages']['blind']
    compare = dict(ref=prior['ref'], seal_sha256=prior['result_sha256'],
                   output_sha256=prior['result']['output_sha256']) if with_standalone else None
    all_pins = [value for key, value in archive.items() if key.endswith('sha256')] + list(labels.values())
    if compare:
        all_pins.extend((compare['seal_sha256'], compare['output_sha256']))
        if compare['ref'] != standalone.REF or prior['status'] != 'OUTPUT_VERIFIED':
            raise ValueError('The exact detached standalone C34 archive is required')
    if any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in all_pins):
        raise ValueError('Unsealed input digest')
    return archive, compare, base


def build(output, with_standalone=True, export_ledger=False, relay_seal=None, relay_ledger=None):
    archive, compare, base = verified_inputs(with_standalone)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('ARCHIVE_SEAL', 'GPU_MANIFEST', 'REQUIRED', 'PRE_VT', 'CASES', 'SCANS')}
    header = ('import csv,json,os,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
              'from math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    methods = [functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit')),
               functions(HERE / 'npx_head_protection.py', ('payload', 'rankings')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               getsource(read_archived_slates), getsource(identity_digest), getsource(hashed_slates), getsource(validate_ledger)]
    if export_ledger and (relay_seal or relay_ledger):
        raise ValueError('Ledger export cannot consume a previously exported ledger')
    if bool(relay_seal) != bool(relay_ledger):
        raise ValueError('The exact relay seal and ledger are required together')
    datasets = [common['WHEEL'] + '/1']
    relay_inputs = None
    if export_ledger:
        owner, name = archive['ref'].split('/')[0], RELAY_SLUG
        constants.update(LEDGER=LEDGER, LEDGER_SEAL=LEDGER_SEAL)
        mounts, outputs = [archive['ref']], [LEDGER_SEAL, LEDGER]
        methods.append(getsource(relay))
        entry = f'relay({archive!r})'
    else:
        owner, name = OWNER, SLUG
        constants.update(RESULT=RESULT, ROWS=ROWS, POLICY=POLICY,
                         STANDALONE_SEAL=standalone.SEAL, STANDALONE_OFFERS=standalone.OFFERS)
        constants.update({key: getattr(panel, key) for key in ('PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')})
        mounts, outputs = [panel.PANEL, panel.C41, panel.PRIOR], [RESULT, ROWS]
        datasets.extend((panel.FOLDS, panel.COMPACT))
        if relay_seal:
            raw_seal, raw_ledger = relay_seal.read_bytes(), relay_ledger.read_bytes()
            read_ledger(raw_seal, raw_ledger, archive)
            relay_inputs = dict(ref=f"{archive['ref'].split('/')[0]}/{RELAY_SLUG}/1",
                                seal_sha256=sha256(raw_seal).hexdigest(), ledger_sha256=sha256(raw_ledger).hexdigest(),
                                blobs=[b85encode(compress(value, 9)).decode('ascii') for value in (raw_seal, raw_ledger)])
        else:
            mounts.insert(0, archive['ref'])
        if compare:
            mounts.append(compare['ref'])
        methods.extend(('from base64 import b85decode\nfrom zlib import decompress',
                        functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('hill',)),
                        functions(HERE / 'npx_head_protection.py', ('summary',)),
                        'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                        'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                        functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                        getsource(panel.load_partition), getsource(read_ledger), getsource(graft_tail),
                        getsource(stage_report), getsource(score)))
        entry = f'score({archive!r}, {compare!r}, {relay_inputs!r})'
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                           *methods, entry)) + '\n'
    compile(runtime, name, 'exec')
    if len(runtime.encode()) >= 1_000_000:
        raise ValueError('The digest-only relay exceeded the script size budget')
    meta = dict(id=f'{owner}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    relay_info = {key: value for key, value in relay_inputs.items() if key != 'blobs'} if relay_inputs else None
    return write_package(output, meta, runtime.encode(), dict(device='CPU', labels_in_detached_grade=not export_ledger,
                         archive=archive, standalone=compare if not export_ledger else None,
                         relay=relay_info, source_runtime_sha256=base['runtime_sha256'], outputs=outputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--without-standalone', action='store_true')
    cli.add_argument('--export-ledger', action='store_true')
    cli.add_argument('--relay-seal', type=Path)
    cli.add_argument('--relay-ledger', type=Path)
    args = cli.parse_args()
    print(json.dumps(build(args.out, not args.without_standalone, args.export_ledger, args.relay_seal, args.relay_ledger)))
