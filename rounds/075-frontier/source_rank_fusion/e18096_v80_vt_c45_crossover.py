"""Compare the frozen VT no-fill and C45 rules on native timsTOF E18096."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import e18096_v80_native_stage_grade as e180
import pluskal_v80_c45_ft_replication as c45_archive
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from real_trace_build import functions
import v80_vt_c45_crossover as combo
import v80_vt_score_only_diagnostic as vt
import v80_vt_score_only_grade as vt_grade


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e18096-v80-vt-c45-crossover'
OWNER = 'jiyujia'
BLIND_VERSION = 2
BLIND = f'{OWNER}/{SLUG}/{BLIND_VERSION}'
SEAL = 'e18096_v80_vt_c45_seal.json'
ORDERS = 'e18096_v80_vt_c45_digest_orders.json'
RESULT = 'e18096_v80_vt_c45_score.json'
CROSS_ARMS = ('stock', 'score_only', 'c45_only', 'score_only_then_c45')
POLICY = (
    'Reproduce the exact native E18096 terminal list and archived VT merge. Compare stock, VT without '
    'bulk fill, the original guarded C45 early-head rule, and C45 applied after no-fill. C45 is limited '
    'to fixed same-formula slots 2–5, observed absence of APEX promotion and finite library_max below '
    '.825. Keep original candidate widths; use stock where no-fill changes list width. Grade the held '
    'timsTOF roster separately with the previously attested stock and score-only controls.'
)


def blind(spec):
    before, stock, records, active, _, apex, actions = verify_panel(spec['archive'])
    early = original_votes(dict(archive_ref=spec['archive']['ref'], gpu_pin=spec['archive']['gpu_archive_sha256']), stock)
    identify = identity_function()
    no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
    changes = Counter(dict.fromkeys(CROSS_ARMS, 0))
    counts = Counter()
    ledger = {}
    for mid, slate in stock.items():
        scores = records.get(mid)
        candidate = merge(before[mid], scores, no_fill) if mid in active and scores is not None else before[mid]
        width_changed = len(candidate) != len(slate)
        vt_slate = slate if width_changed else candidate
        strength = actions[mid]['library_max']
        eligible = apex[mid] is False and strength is not None and isfinite(strength) and strength < LOCK
        if actions[mid]['guarded_no_apex_weak'] is not eligible:
            raise ValueError('Original C45 protection evidence differs')
        stock_slot, _ = c45_choice(slate, early[mid], eligible, identify)
        vt_slot, _ = c45_choice(vt_slate, early[mid], eligible, identify)
        slates = dict(stock=slate, score_only=vt_slate, c45_only=transpose(slate, stock_slot),
                      score_only_then_c45=transpose(vt_slate, vt_slot))
        orders = {arm: [identity_digest(key) for key in keys(rows, identify)] for arm, rows in slates.items()}
        for arm in CROSS_ARMS:
            changes[arm] += orders[arm] != orders['stock']
        counts.update(width_abstentions=width_changed, c45_eligible=eligible, c45_stock_swaps=bool(stock_slot),
                      c45_score_only_swaps=bool(vt_slot), c45_changed_slot=stock_slot != vt_slot,
                      vt_changed=orders['score_only'] != orders['stock'])
        ledger[mid] = orders
    if len(ledger) != spec['archive']['cases'] or changes['score_only'] != spec['vt_actions']:
        raise ValueError('Previously verified no-fill control differs')
    raw = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDERS).write_bytes(raw)
    seal = dict(status='sealed', blind_ref=BLIND, policy=POLICY, spec=spec, no_labels=True, competition_submission=False,
                raw_structures_exported=False, new_model_requests=0, stock_csv_byte_parity=True,
                cases=len(ledger), scans=spec['archive']['scans'], arms=list(CROSS_ARMS),
                counts=dict(counts), actions=dict(changes), orders_sha256=sha256(raw).hexdigest())
    (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def grade(blind_pin, spec, control):
    seal_path = exact_input(inputs, BLIND, SEAL, blind_pin)
    seal = json.loads(seal_path.read_bytes())
    if (seal['status'], seal['blind_ref'], seal['policy'], seal['spec'], seal['no_labels'], seal['competition_submission'],
        seal['new_model_requests'], seal['stock_csv_byte_parity'], seal['arms']) != (
            'sealed', BLIND, POLICY, spec, True, False, 0, True, list(CROSS_ARMS)):
        raise ValueError('Expected exact blinded E18096 crossover')
    ledger = json.loads(exact_input(inputs, BLIND, ORDERS, seal['orders_sha256']).read_bytes())
    groups, _, labels, audit = load_partition()
    rank_path = exact_input(inputs, control['ref'], control['rows'], control['rows_sha256'])
    with rank_path.open(newline='') as stream:
        originals = list(csv.DictReader(stream))
    native = {row['molecule_id']: int(row['terminal']) for row in originals}
    if (len(originals) != CASES or len(native) != CASES or native.keys() != labels.keys()
            or ledger.keys() != labels.keys() or groups.keys() != labels.keys() or audit['excluded']
            or sum(map(len, groups.values())) != SCANS or audit['source_hashes'] != control['label_inputs']):
        raise ValueError('Detached stock ranks and frozen truth do not bind the exact roster')
    records, strict, actions = [], [], Counter(dict.fromkeys(CROSS_ARMS, 0))
    for mid, orders in ledger.items():
        label = labels[mid]
        target = identity_digest(label['identity'])
        if set(orders) != set(CROSS_ARMS) or any(
                len(values) != len(orders['stock']) or not 1 <= len(values) <= 25
                or len(set(values)) != len(values) or any(not re.fullmatch('[a-f0-9]{64}', key) for key in values)
                for values in orders.values()):
            raise ValueError('Invalid sealed order or budget')
        row = dict(molecule_id=mid, scaffold=label['scaffold'] or mid)
        for arm in CROSS_ARMS:
            row[arm] = next((rank for rank, key in enumerate(orders[arm], 1) if key == target), 0)
            actions[arm] += orders[arm] != orders['stock']
        if row['stock'] != native[mid]:
            raise ValueError('The authentic terminal rank differs from the prior detached archive')
        records.append(row)
        if label['train_scaffold_disjoint'] and label['prior_scaffold_disjoint']:
            strict.append(row)
    if dict(actions) != seal['actions'] or len(strict) != 7:
        raise ValueError('Blinded action totals or the strict scaffold group differ')

    def aggregate(group, arm, reference):
        stats = summary(group, arm, reference)
        stats['cutoffs'] = {str(key): dict(count=value['count'], gained=len(value['gained']), lost=len(value['lost']))
                            for key, value in stats['cutoffs'].items()}
        return stats

    metrics = {name: {arm: aggregate(rows, arm, 'stock') for arm in CROSS_ARMS}
               for name, rows in (('all', records), ('both_scaffold_disjoint', strict))}
    for arm in ('stock', 'score_only'):
        expected = control['verified_vt'][arm]
        measured = metrics['all'][arm]
        if (abs(measured['mrr25'] - expected['mrr25']) > 1e-14 or measured['cutoffs'] != expected['cutoffs']):
            raise ValueError('An independently verified VT arm changed')
    result = dict(status='scored', cases=len(records), scans=SCANS, blind_sha256=blind_pin, actions=dict(actions),
                  metrics=metrics, extra_c45={
                    name: aggregate(rows, 'score_only_then_c45', 'score_only')
                    for name, rows in (('all', records), ('both_scaffold_disjoint', strict))},
                  individual_rows_exported=False, competition_submission=False, new_model_requests=0)
    (out / CROSS_RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, author, blind_pin=None):
    spec = vt.inputs_from_verified_receipts()['e18096']
    read = lambda name: json.loads((combo.REFS / f'075-{name}-2026-11-30.json').read_bytes())
    previous = read('v80-vt-score-only-blind')['result']['panels']['e18096']
    if any(previous[key] != value for key, value in spec.items()) or previous['stock_csv_byte_parity'] is not True:
        raise ValueError('The original native archive differs from the verified no-fill control')
    spec = dict(archive=spec, vt_actions=previous['actions']['score_only'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if stage == 'blind':
        fields = {key: getattr(combo.ATTRIBUTION.archived, key)
                  for key in ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')}
        fields.update({key: getattr(combo.ATTRIBUTION, key)
                       for key in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'RULE')})
        fields.update(AUTHOR_SHA=combo.ATTRIBUTION.archived.V80_SHA, ARCHIVE_SEAL=fields['BLIND_SEAL'], BLIND=BLIND,
                      METRIC_PIN=combo.METRIC_PIN, ARMS=combo.ARMS, BRANCHES=combo.BRANCHES, LOCK=combo.LOCK,
                      POLICY=POLICY, CROSS_ARMS=CROSS_ARMS, SEAL=SEAL, ORDERS=ORDERS)
        original_votes = replace_once(getsource(c45_archive.original_votes),
                                      "mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL)",
                                      "mounted(ARCHIVE_SEAL, config['archive_ref'].split('/')[1])")
        code = '\n\n'.join((
            'import csv,json,subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
            'from hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
            'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in fields.items()),
            functions(combo.ATTRIBUTION.archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
            functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
            functions(HERE / 'npx_head_protection.py', ('payload', 'rankings')),
            functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            run_path(str(HERE.parent / 'vt_fill/build.py'))['auth_merge'](author).decode(),
            *map(getsource, (vt.verify_panel, combo.ATTRIBUTION.keys, vt_grade.identity_digest,
                            combo.c45.ranks, combo.c45.molecular_formula, combo.c45.nominate, combo.c45_choice,
                            combo.transpose)), original_votes,
            getsource(blind), f'blind({spec!r})'))
        slug, mounts, datasets, outputs = SLUG, [spec['archive']['ref']], [common['WHEEL'] + '/1'], [SEAL, ORDERS]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Expected the actual blinded aggregate SHA-256')
        old = read('e18096-v80-native-stage-score')['stages']['grade']
        vt_scores = read('v80-vt-score-only-grade')['result']['panels']['e18096']['groups']['all']
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'base'
            prior = e180.build(path)
            if any(prior[key] != old['package'][key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
                raise ValueError('The detached E18096 score package changed')
            prefix, marker, _ = (path / 'run.py').read_text().rpartition('\nscore(')
            if not marker:
                raise ValueError('Missing original scoring entry point')
            metadata = json.loads((path / 'kernel-metadata.json').read_bytes())
        control = dict(ref=old['ref'], rows=e180.ROWS, rows_sha256=old['result']['rows_sha256'],
                       label_inputs=old['result']['archive']['label_inputs'],
                       verified_vt={arm: vt_scores[arm] for arm in ('stock', 'score_only')})
        fields = dict(CROSS_ARMS=CROSS_ARMS, BLIND=BLIND, SEAL=SEAL, ORDERS=ORDERS, CROSS_RESULT=RESULT, POLICY=POLICY)
        code = '\n\n'.join((prefix, 'from hashlib import file_digest',
                            '\n'.join(f'{key}={value!r}' for key, value in fields.items()),
                            getsource(vt_grade.exact_input), getsource(grade), f'grade({blind_pin!r},{spec!r},{control!r})'))
        slug, mounts = SLUG + '-score', [BLIND, old['ref'], *metadata['kernel_sources']]
        datasets, outputs = metadata['dataset_sources'], [RESULT]
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=list(dict.fromkeys(mounts)), dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, (code + '\n').encode(),
                         dict(outputs=outputs, device='CPU', labels_mounted=stage == 'grade'),
                         version=BLIND_VERSION if stage == 'blind' else 1)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path, default=combo.ATTRIBUTION.AUTHOR)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
