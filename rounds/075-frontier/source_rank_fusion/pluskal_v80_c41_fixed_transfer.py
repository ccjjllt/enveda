"""Replicate fixed C41 priority on the source-held Pluskal64 Orbitrap archive."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import pc_guard_blind_score as archived
import pluskal_v80_acquisition_archive as pluskal
import pluskal_v80_c45_ft_replication as previous
import pluskal_v80_vt_score_only as bound
import riken_v80_ft_terminal_transfer as terminal
from e18096_v80_c41_physical_head import formula
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
BLIND_REF = 'qingyu1232/enveda-075-pluskal-c41-fixed/1'
GRADE_REF = 'jiyujia/enveda-075-pluskal-c41-score/1'
SEAL = 'pluskal_c41_transfer_seal.json'
PLAN = 'pluskal_c41_transfer_blind.json'
SCORE = 'pluskal_c41_transfer_score.json'
EARLY = 'e004_candidate_inputs.json'
ARMS = ('stock', 'fixed_c41', 'guarded_c41', 'guarded_tail', 'oracle_fixed_vs_stock')
POLICY = (
    'Use the exact v80 Pluskal64 stock and archived C41 order. Fixed priority places all C41 identities '
    'before the stock fill. Guarded priority further requires finite library confidence below 0.825, '
    'an observed unchanged APEX head and complete stages. The tail comparator preserves the stock '
    'first five and can replace up to three final slots with distinct archived C41 candidates sharing '
    'the neutral molecular formula of the original first identity. Keep each original candidate width. '
    'The blind phase emits anonymous identity digests only; independent producer labels enter only at '
    'grading. No model requests, fitting or competition submission.'
)


def write_json(name, content):
    raw = (json.dumps(content, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (OUT / name).write_bytes(raw)
    return sha256(raw).hexdigest()


def compose(stock, early, eligible, identify):
    current = list(map(identify, stock))
    if (None in current or len(current) != len(set(current)) or not 1 <= len(current) <= 25
            or not isinstance(early, list) or len(early) > 25):
        raise ValueError('Invalid original candidate width or identity')
    c41 = {}
    for literal in early:
        identity = identify(literal)
        if identity is not None:
            c41.setdefault(identity, literal)
    priority = list(dict.fromkeys([*c41, *current]))[:len(current)]
    incumbent_formula = formula(stock[0])
    replacements = ([key for key, literal in c41.items()
                     if key not in current and formula(literal) == incumbent_formula]
                    if incumbent_formula and eligible else [])
    width = min(len(replacements), 3, max(0, len(current) - 5))
    tail = current[:len(current) - width] + replacements[:width]
    orders = (current, priority, priority if eligible else current, tail)
    return dict(eligible=eligible, c41=list(map(key_digest, c41)),
                orders={arm: list(map(key_digest, sequence))
                        for arm, sequence in zip(ARMS[:-1], orders, strict=True)})


def freeze():
    if any(INPUTS.rglob('native_head_validation_labels.json')) or any(INPUTS.rglob('train.parquet')):
        raise ValueError('Blind slate replay must exclude producer labels and training rows')
    stock, _, _, evidence, stock_pin = frozen_stock(CONFIG)
    path = mounted(CONFIG['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    gpu = json.loads(payload(path.with_name(ARCHIVE), CONFIG['gpu_pin']))
    if stock_pin != CONFIG['stock_pin'] or gpu['hashes'][EARLY] != CONFIG['c41_pin']:
        raise ValueError('Expected the original stock and pre-fusion candidate archive pins')
    c41 = json.loads(payload(path.with_name(EARLY), CONFIG['c41_pin']))['pubchem']
    if stock.keys() != c41.keys() or len(stock) != CASES:
        raise ValueError('Original terminal and C41 rosters differ')

    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = {mid: compose(slate, c41[mid]['pc'], evidence[mid]['eligible'], identify)
            for mid, slate in sorted(stock.items())}
    actions = dict(eligible=sum(item['eligible'] for item in rows.values()),
                   native_c41_nonempty=sum(bool(item['c41']) for item in rows.values()),
                   native_c41_total=sum(len(item['c41']) for item in rows.values()))
    actions.update({arm: sum(item['orders'][arm] != item['orders']['stock'] for item in rows.values())
                    for arm in ARMS[1:-1]})
    pin = write_json(PLAN, rows)
    report = dict(status='sealed', cases=CASES, scans=SCANS, policy=POLICY,
                  orders_sha256=pin, input=CONFIG, actions=actions, labels_mounted=False,
                  individual_structures_exported=False, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(seal_sha256=write_json(SEAL, report), **report), allow_nan=False), flush=True)


def grade():
    blind, raw = (zlib.decompress(base64.b64decode(text)) for text in RELAY)
    seal = json.loads(blind)
    if (sha256(blind).hexdigest() != SEAL_PIN or sha256(raw).hexdigest() != seal['orders_sha256']
            or seal['status'] != 'sealed' or seal['input'] != CONFIG or seal['policy'] != POLICY
            or (seal['cases'], seal['scans'], seal['labels_mounted'], seal['competition_submission'])
            != (CASES, SCANS, False, False)):
        raise ValueError('Independent scoring received a different anonymous slate seal')
    plan = json.loads(raw)
    prior = checked(mounted(INPUTS, PRIOR_REF, PRIOR_RESULT), CONTROL['result_pin'])
    published = json.loads(prior.read_bytes())
    if (published['status'] != 'scored' or published['input_pins'] != CONTROL['pins']
            or published['labels_seal_sha256'] != CONTROL['labels_pin']
            or published['rows_sha256'] != CONTROL['rows_pin']):
        raise ValueError('Detached stock control differs from the original producer grade')
    with checked(prior.with_name(PRIOR_ROWS), CONTROL['rows_pin']).open(newline='') as stream:
        expected = {row['molecule_id']: row for row in csv.DictReader(stream)}
    labels = partition_labels(INPUTS, LABEL_REF, CONTROL['labels_pin'], CONTROL['pins']['roster_pin'])
    if {row['molecule_id'] for row in labels} != plan.keys() or plan.keys() != expected.keys():
        raise ValueError('Producer labels, original stock ranks and anonymous candidate orders differ')

    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        identity = identify(label['truth_smiles'])
        if identity is None or json.loads(json.dumps(identity)) != label['official_identity']:
            raise ValueError('Independent producer identity normalization did not reproduce')
        key = key_digest(identity)
        item = plan[mid]
        orders = item['orders']
        if (set(orders) != set(ARMS[:-1]) or
                any(len(order) != len(orders['stock']) or len(set(order)) != len(order)
                    for order in orders.values()) or orders['guarded_tail'][:5] != orders['stock'][:5] or
                (not item['eligible'] and any(orders[arm] != orders['stock'] for arm in ARMS[2:-1]))):
            raise ValueError('An archived order violates its frozen guard, width or protected slots')
        ranks = {arm: order.index(key) + 1 if key in order else 0 for arm, order in orders.items()}
        if ranks['stock'] != int(expected[mid]['stock']) or label['scaffold_component'] != expected[mid]['scaffold']:
            raise ValueError('Independent original stock ranks differ')
        ranks['oracle_fixed_vs_stock'] = min((value for value in (ranks['stock'], ranks['fixed_c41']) if value),
                                             default=0)
        rows.append(dict(molecule_id=mid, scaffold=label['scaffold_component'], **ranks,
                         guarded=item['eligible'], native_nonempty=bool(item['c41']), native_truth=key in item['c41']))

    def compare(members):
        report = dict(cases=len(members), native_truth_in_c41=sum(row['native_truth'] for row in members),
                      original_misses=sum(not row['stock'] for row in members),
                      native_truth_in_original_misses=sum(row['native_truth'] and not row['stock'] for row in members))
        if members:
            report['metrics'] = {arm: summary(members, arm, 'stock') for arm in ARMS}
            for result in report['metrics'].values():
                for cutoff in result['cutoffs'].values():
                    cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
        return report

    all_rows = compare(rows)
    panels = dict(all=all_rows, guarded=compare([row for row in rows if row['guarded']]),
                  native_nonempty=compare([row for row in rows if row['native_nonempty']]))
    report = dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY, blind_ref=BLIND_REF,
                  blind_seal_sha256=SEAL_PIN, prior_sha256=CONTROL['result_pin'],
                  labels_sha256=CONTROL['labels_pin'], stock_rank_parity=len(rows),
                  actions=seal['actions'], panels=panels, individual_rows_exported=False,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(result_sha256=write_json(SCORE, report), **report), allow_nan=False), flush=True)


def build(stage, out, relay_dir=None, seal_pin=None, version=1, blind_version=1):
    spec, control = bound.verified_inputs()
    archive = json.loads((pluskal.REFS / '075-pluskal-v80-source-held-2026-11-30.json').read_bytes())
    gpu_hashes = archive['stages']['archive']['gpu_archive']['hashes']
    config = dict(archive_ref=spec['ref'], archive_pin=spec['seal_sha256'], gpu_pin=spec['gpu_archive_sha256'],
                  query_pin=spec['query_sha256'], bridge_pin=control['pins']['bridge_pin'],
                  stock_pin=spec['stock_sha256'], c41_pin=gpu_hashes[EARLY])
    constants = {k: globals()[k] for k in ('ARMS', 'POLICY', 'BLIND_REF', 'GRADE_REF', 'SEAL', 'PLAN', 'SCORE', 'EARLY')}
    blind_ref = f'{BLIND_REF.rsplit("/", 1)[0]}/{version if stage == "blind" else blind_version}'
    constants.update(CONFIG=config, CASES=spec['cases'], SCANS=spec['scans'], BLIND_REF=blind_ref)
    imports = ('import base64,csv,json,math,re,subprocess,sys,zlib\n'
               'from collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import BytesIO,StringIO\nfrom pathlib import Path\n'
               'inputs=INPUTS=Path("/kaggle/input"); OUT=Path("/kaggle/working")')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    code = [
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(previous.key_digest),
        getsource(write_json),
    ]
    if stage == 'blind':
        constants.update(ARCHIVE_SEAL=archived.BLIND_SEAL, ARCHIVE=archived.ARCHIVE,
                         STOCK=archived.STOCK, PRE=archived.PRE_APEX, POST=archived.POST_APEX,
                         APEX=archived.APEX, ACTIONS=archived.ACTIONS, LIBRARY=archived.LIBRARY, V80=archived.V80_SHA)
        code.extend(('import pyarrow.parquet as pq',
                     functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings')),
                     getsource(terminal.frozen_stock), getsource(formula), getsource(compose), getsource(freeze)))
        ref, mounts, files, entry = blind_ref, [spec['ref']], [SEAL, PLAN], 'freeze()'
    else:
        if relay_dir is None or not re.fullmatch('[a-f0-9]{64}', seal_pin or ''):
            raise ValueError('Require the exact verified blind seal and its anonymous orders')
        blind, plan = ((relay_dir / name).read_bytes() for name in (SEAL, PLAN))
        witness = json.loads(blind)
        if (sha256(blind).hexdigest() != seal_pin or sha256(plan).hexdigest() != witness['orders_sha256']
                or witness['input'] != config):
            raise ValueError('Anon relay differs from the exact blind artifact')
        literals = tuple(base64.b64encode(zlib.compress(raw, 9)).decode('ascii') for raw in (blind, plan))
        constants.update(CONTROL=control, LABEL_REF=bound.LABEL_REF, PRIOR_REF=bound.PRIOR_REF,
                         PRIOR_RESULT=previous.RESULT, PRIOR_ROWS=previous.ROWS, RELAY=literals, SEAL_PIN=seal_pin)
        constants.update({key: getattr(pluskal, key) for key in ('LABEL_SEAL', 'LABELS', 'SOURCE', 'INSTRUMENT')})
        code.extend((functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                     getsource(pluskal.partition_labels), functions(HERE / 'npx_head_protection.py', ('summary',)),
                     getsource(grade)))
        ref, mounts, files, entry = GRADE_REF, [bound.LABEL_REF, bound.PRIOR_REF], [SCORE], 'grade()'
    name = ref.rsplit('/', 1)[0]
    meta = dict(id=name, title=name.split('/')[-1], code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    source = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *code, entry)) + '\n'
    compile(source, 'run.py', 'exec')
    return pluskal.write_package(out, meta, source.encode(), dict(device='CPU', outputs=files,
                                labels_mounted=stage == 'grade', new_model_requests=0), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--relay-dir', type=Path)
    cli.add_argument('--seal-pin')
    cli.add_argument('--version', type=int, default=1)
    cli.add_argument('--blind-version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
