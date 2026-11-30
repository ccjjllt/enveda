"""Replay frozen C45 and FT rules on Pluskal64, with independent Kaggle scoring."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import c45_terminal_witness as c45
import pc_guard_blind_score as original
import pluskal_v80_acquisition_archive as panel
from real_trace_build import functions
from riken_c45_terminal_witness import METRIC_PIN
import riken_v80_c45_ft_combination as combo
import riken_v80_ft_terminal_transfer as ft


HERE = Path(__file__).resolve().parent
OWNERS = ('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt')
SLUG = 'enveda-075-pluskal-v80-c45-ft'
SEAL = 'pluskal_v80_c45_ft_seal.json'
DECISIONS = 'pluskal_v80_c45_ft_decisions.json'
RESULT = 'pluskal_v80_c45_ft_result.json'
ROWS = 'pluskal_v80_c45_ft_rows.csv'
POLICY = (
    'Apply the independently evaluated RIKEN C45 early-only and FT terminal rules to the exact native '
    'Pluskal64 v80 archive. FT holds out Pluskal, uses the same five-source bank, and applies the '
    'same mass windows, copy rejection, score and protection thresholds. C45 precedes FT in the two '
    'combined arms. The primary comparison is C45 then FT at rank 2 versus C45 alone.'
)


def key_digest(key):
    return sha256(json.dumps(key, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def normalized_digests(slate, identify):
    keys = list(map(identify, slate))
    if len(keys) > 25 or None in keys or len(set(keys)) != len(keys):
        raise ValueError('Unexpected official candidate budget or identity')
    return list(map(key_digest, keys))


def original_votes(config, stock):
    path = mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    gpu = json.loads(payload(path.with_name(ARCHIVE), config['gpu_pin']))
    audit = json.loads(payload(path.with_name('candidate_audit.json'), gpu['hashes']['candidate_audit.json']))
    early_pin = gpu['hashes']['baseline_submission.csv']
    if (audit['baseline_sha256'] != early_pin or audit['metric_source_sha256'] != METRIC_PIN
            or audit['monotone_rank_assertions_passed'] is not True):
        raise ValueError('C45 was not sealed by the native v80 run')
    early = rankings(payload(path.with_name('baseline_submission.csv'), early_pin))
    if early.keys() != stock.keys():
        raise ValueError('Archived C45 and terminal rosters differ')
    return early


def predict(out, config):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    stock, before, after, route, stock_pin = frozen_stock(config)
    early = original_votes(config, stock)
    bridge = mounted(config['bridge_ref'].split('/')[1], 'acquisition_bridge_seal.json')
    observed = json.loads(payload(bridge, config['bridge_pin']))
    if (observed['source_holdout'] != ['pluskal'] or observed['source'] != SOURCE
            or observed['instrument'] != INSTRUMENT or observed['labels_exported']
            or observed['roster_sha256'] != config['roster_pin']):
        raise ValueError('Expected the Pluskal held-source anonymous query bridge')
    queries = physical_queries(config, stock)
    train = pq.ParquetFile(source_train(inputs))
    identify, counters = identity_function(), Counter()
    bank = index_ft(train, queries, identify, counters)
    offsets = {idx: mass for identities in bank.values() for refs in identities.values()
               for _, idx, mass, *_ in refs}
    measured = {}
    for idx, row in fetch(train, offsets, SCANS_COLUMNS).items():
        mass = offsets[idx]
        masked = copied_spectrum(mass, *(row[name] for name in SCANS_COLUMNS))
        counters['native_mask_removed'] += masked
        measured[idx] = None if masked else peaks(dict(row, precursor_mz=mass), False)

    decisions = {}
    for mid, slate in sorted(stock.items()):
        flag, reference = route[mid]['apex_promotion'], route[mid]['library_max']
        c45_ok = flag is False and reference is not None and reference < LOCK
        try:
            option = nominate(slate, early[mid], dict.fromkeys(BRANCHES, ()), False, identify) if c45_ok else None
            slot, reason = (option['slots']['early_only'], option['reason']) if option else (0, 'protected')
        except ValueError:
            slot, reason = 0, 'invalid_metric_identity'
        entries = ranked_ft(queries[mid], bank[mid], measured, counters)
        eligible = route[mid]['eligible']
        best = entries[0]['score'] if entries else None
        target = 0
        if eligible and best is not None:
            target = 1 if best >= .80 else 2 if best >= .72 else 0
        ft_digests = normalized_digests([row['smiles'] for row in entries], identify)
        pre, post = ({key_digest(key) for smiles in stage[mid] if (key := identify(smiles)) is not None}
                     for stage in (before, after))
        decisions[mid] = dict(
            stock=normalized_digests(slate, identify), slot=slot, c45_reason=reason,
            c45_eligible=c45_ok, ft_eligible=eligible, apex_promotion=flag, library_max=reference,
            ft=[dict(key=key, score=row['score'], in_pre_apex=key in pre, in_post_apex=key in post)
                for key, row in zip(ft_digests, entries, strict=True)],
            target=target, usable_scans=len(queries[mid]),
        )
    digest = dump(out / DECISIONS, decisions)
    dump(out / SEAL, dict(status='sealed', inputs=config, policy=POLICY, stock_sha256=stock_pin,
                         decisions_sha256=digest, cases=CASES, scans=SCANS, train_sha256=TRAIN_SHA,
                         bank_sources=sorted(BANK_SOURCES), counters=dict(counters), competition_submission=False,
                         no_labels=True, normalized_identities_are_hashes=True, new_model_requests=0))


def compose(case):
    stock = case['stock']
    slot, assigned, entries = case['slot'], case['target'], case['ft']
    reference = case['library_max']
    valid = case['apex_promotion'] is False and reference is not None and math.isfinite(reference) and reference < .825
    first = entries[0] if entries else None
    score = first['score'] if first else 0.
    eligible = case['ft_eligible']
    target = 1 if eligible and score >= .80 else 2 if eligible and score >= .72 else 0
    if (not 1 <= len(stock) <= 25 or len(set(stock)) != len(stock) or len(entries) > 25
            or len({r['key'] for r in entries}) != len(entries)
            or any(a['score'] < b['score'] for a, b in zip(entries, entries[1:]))
            or any(not re.fullmatch('[a-f0-9]{64}', key) for key in (*stock, *(row['key'] for row in entries)))
            or any(not math.isfinite(item['score']) for item in entries)
            or (eligible and not valid) or assigned != target or case['c45_eligible'] != valid
            or (slot and (not valid or not 2 <= slot <= min(5, len(stock))))):
        raise ValueError('Malformed blind decisions or changed C45/FT protections')
    early = stock.copy()
    if slot:
        early[0], early[slot - 1] = early[slot - 1], early[0]
    leader = {'smiles': first['key']} if first else None
    second = 2 if target else 0
    identify = str
    arms = dict(stock=stock, c45=early, ft_terminal=terminal(stock, leader, target, identify),
                ft_rank2=terminal(stock, leader, second, identify),
                c45_then_ft_terminal=terminal(early, leader, target, identify),
                c45_then_ft_rank2=terminal(early, leader, second, identify))
    if (arms['ft_rank2'][0] != stock[0] or arms['c45_then_ft_rank2'][0] != early[0]
            or any(len(slate) != len(stock) or len(set(slate)) != len(slate) for slate in arms.values())):
        raise ValueError('A protected head or candidate budget changed')
    return arms


def grade(out, prediction_ref, prediction_pin, expectation, labels_ref, labels_pin, relayed=None):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if relayed is None:
        path = mounted(prediction_ref.split('/')[1], SEAL)
        raw_seal = payload(path, prediction_pin)
    else:
        raw_seal, raw_decisions = (zlib.decompress(base64.b64decode(item, validate=True)) for item in relayed)
        if sha256(raw_seal).hexdigest() != prediction_pin:
            raise ValueError('Relayed blind prediction seal SHA differs')
    seal = json.loads(raw_seal)
    config = seal['inputs']
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['competition_submission']
            or seal['new_model_requests'] or not seal['normalized_identities_are_hashes']
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['policy'] != POLICY
            or expectation != {name: config[name] for name in expectation}):
        raise ValueError('Prediction seal disagrees with the source-held v80 experiment pins')
    if relayed is None:
        raw_decisions = payload(path.with_name(DECISIONS), seal['decisions_sha256'])
    if sha256(raw_decisions).hexdigest() != seal['decisions_sha256']:
        raise ValueError('Relayed normalized identity bytes differ')
    decisions = json.loads(raw_decisions)
    rows_by_id = partition_labels(inputs, labels_ref, labels_pin, config['roster_pin'])
    if set(decisions) != {row['molecule_id'] for row in rows_by_id}:
        raise ValueError('Anonymous predictions and independent label rosters differ')
    identify = identity_function()
    rows = []
    for label in rows_by_id:
        mid = label['molecule_id']
        key = identify(label['truth_smiles'])
        if key is None or json.loads(json.dumps(key)) != label['official_identity']:
            raise ValueError('Identity cannot be independently normalized')
        truth = key_digest(key)
        case = decisions[mid]
        arms = compose(case)
        found = next((item for item in case['ft'] if item['key'] == truth), None)
        rows.append(dict(
            molecule_id=mid, scaffold=label['scaffold_component'],
            **{name: slate.index(truth) + 1 if truth in slate else 0 for name, slate in arms.items()},
            c45_changed=arms['c45'] != arms['stock'], ft_changed=arms['ft_terminal'] != arms['stock'],
            ft_rank2_changed=arms['ft_rank2'] != arms['stock'],
            combined_ft_changed=arms['c45_then_ft_terminal'] != arms['c45'],
            combined_rank2_changed=arms['c45_then_ft_rank2'] != arms['c45'],
            combined_ft_changed_c45_head=arms['c45_then_ft_terminal'][0] != arms['c45'][0],
            ft_true_outside_stock=found is not None and truth not in arms['stock'],
            ft_true_outside_pre_apex=found is not None and not found['in_pre_apex'],
        ))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    actions = {name: sum(row[name] for row in rows) for name in rows[0] if 'changed' in name}
    actions['c45_and_ft'] = sum(row['c45_changed'] and row['ft_changed'] for row in rows)
    actions['c45_and_ft_rank2'] = sum(row['c45_changed'] and row['ft_rank2_changed'] for row in rows)
    result = dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY, input_pins=expectation, prediction_ref=prediction_ref,
                  prediction_seal_sha256=prediction_pin, labels_seal_sha256=labels_pin,
                  rows_sha256=digest(table), actions=actions, competition_submission=False,
                  new_model_requests=0, metrics={arm: summary(rows, arm, 'stock') for arm in COMBO_ARMS},
                  against_c45={arm: summary(rows, arm, 'c45') for arm in COMBO_ARMS[-2:]},
                  ft_true_outside_stock=sum(row['ft_true_outside_stock'] for row in rows),
                  ft_true_outside_pre_apex=sum(row['ft_true_outside_pre_apex'] for row in rows))
    dump(out / RESULT, result)
    print(json.dumps(result['against_c45']), flush=True)


def package(stage, owner, out, archive_ref, archive_pin, gpu_pin, bridge_mount_ref=None, prediction_ref=None,
            prediction_pin=None, prediction_seal_file=None, prediction_decisions_file=None, version=1):
    ref_pattern = rf'(?:{"|".join(OWNERS)})/[a-z0-9-]+/[1-9][0-9]*'
    if (owner not in OWNERS or version < 1 or not re.fullmatch(ref_pattern, archive_ref)
            or any(not re.fullmatch('[a-f0-9]{64}', value) for value in (archive_pin, gpu_pin))):
        raise ValueError('Use exact immutable Kaggle refs and SHA-256 pins')
    receipt = json.loads((panel.REFS / '075-pluskal-v80-source-held-2026-11-30.json').read_bytes())
    bridge = receipt['stages']['bridge']
    if (bridge['status'] != 'VERIFIED' or bridge['seal']['labels_exported']
            or bridge['seal']['cases'] != panel.CASES or bridge['seal']['scans'] != 128):
        raise ValueError('The Pluskal acquisition bridge must be verified first')
    _, labels = panel.pinned_rosters()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    base = run_path(str(ft.SUPPORT / 'learned_peak_pairs.py'))
    expectation = dict(archive_pin=archive_pin, gpu_pin=gpu_pin, roster_pin=bridge['seal']['roster_sha256'],
                       bridge_pin=bridge['seal_sha256'], query_pin=bridge['seal']['output_sha256']['test.parquet'])
    constants = dict(POLICY=POLICY, SEAL=SEAL, DECISIONS=DECISIONS, RESULT=RESULT, ROWS=ROWS,
                     CASES=panel.CASES, SCANS=bridge['seal']['scans'], SOURCE=panel.SOURCE,
                     INSTRUMENT=panel.INSTRUMENT, COMBO_ARMS=combo.ARMS)
    preamble = ('import base64,csv,json,math,re,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
                'from functools import lru_cache\nfrom hashlib import sha256,file_digest\n'
                'from io import BytesIO,StringIO\nfrom pathlib import Path\n'
                'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    libs = [
        common['METRIC_BOOTSTRAP'],
        functions(HERE / 'npx_head_protection.py', ('mounted', 'payload', 'dump', 'rankings', 'summary')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(key_digest),
    ]
    if stage == 'predict':
        mounted_bridge = bridge_mount_ref or bridge['ref']
        if not re.fullmatch(ref_pattern, mounted_bridge):
            raise ValueError('Use the exact completed anonymous bridge or byte-identical mirror')
        config = dict(expectation, archive_ref=archive_ref, bridge_ref=mounted_bridge)
        constants.update(V80=panel.BASE_SHA, ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE,
                         STOCK=original.STOCK, PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX,
                         ACTIONS=original.ACTIONS, LIBRARY=original.LIBRARY, ADDUCT=ft.ADDUCT,
                         META_COLUMNS=ft.META_COLUMNS, METRIC_PIN=METRIC_PIN,
                         ARMS=c45.ARMS, BRANCHES=c45.BRANCHES, LOCK=c45.LOCK,
                         **{key: base[key] for key in ('TRAIN_SHA', 'COMPETITION', 'SEED', 'MAX_REFS',
                                                       'MAX_ALTERNATIVES', 'TOL', 'SCANS_COLUMNS')})
        mask = functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks', 'copied_spectrum'))
        lazy, end = mask.index('    if COPIES is None:'), mask.index('    nearby =')
        mask = mask[:lazy] + "    if COPIES is None:\n        raise ValueError('Anonymous query copies must be pinned first')\n" + mask[end:]
        mask = re.sub(r'\bpeaks\(', 'original_mask_peaks(', mask)
        libs += [
            'import numpy as np\nimport pyarrow.parquet as pq',
            "NEUTRAL_SHIFT={'[M+H]+': -1.007276}",
            f'BANK_SOURCES=frozenset({sorted(base["BANK_SOURCES"])!r})',
            'COPIES=None',
            mask,
            functions(ft.SUPPORT / 'run.py', ('norm', 'peaks', 'dot', 'copy')),
            functions(ft.SUPPORT / 'learned_peak_pairs.py', ('file_sha', 'pin', 'source_train', 'code_hash',
                                                          'is_ft', 'fetch', 'matches')),
            *(getsource(fn) for fn in (ft.frozen_stock, ft.physical_queries, ft.index_ft, ft.ranked_ft,
                                       c45.ranks, c45.molecular_formula, c45.nominate,
                                       normalized_digests, original_votes, predict)),
            f'predict(out,{config!r})',
        ]
        slug, mounts = SLUG, [archive_ref, mounted_bridge]
        competitions, outputs = [base['COMPETITION']], [SEAL, DECISIONS]
    else:
        if (owner != 'jiyujia' or not re.fullmatch(ref_pattern, prediction_ref or '')
                or not re.fullmatch('[a-f0-9]{64}', prediction_pin or '')):
            raise ValueError('Detached grading must use the J label account and an exact blind result pin')
        relayed = None
        if prediction_seal_file is not None or prediction_decisions_file is not None:
            if prediction_seal_file is None or prediction_decisions_file is None:
                raise ValueError('Relay both exact blind artifacts together')
            raw_seal = prediction_seal_file.read_bytes()
            seal = json.loads(raw_seal)
            raw_decisions = prediction_decisions_file.read_bytes()
            if (len(raw_seal) > 8000 or len(raw_decisions) > 700000
                    or sha256(raw_seal).hexdigest() != prediction_pin
                    or sha256(raw_decisions).hexdigest() != seal['decisions_sha256']
                    or not seal['normalized_identities_are_hashes'] or not seal['no_labels']
                    or seal['competition_submission'] or seal['policy'] != POLICY
                    or expectation != {name: seal['inputs'][name] for name in expectation}):
                raise ValueError('Relay requires the sealed hash-only anonymous prediction')
            relayed = [base64.b64encode(zlib.compress(raw, 9)).decode('ascii')
                       for raw in (raw_seal, raw_decisions)]
        constants.update(LABEL_SEAL=panel.LABEL_SEAL, LABELS=panel.LABELS)
        label_mount = functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked'))
        label_mount = label_mount.replace('def mounted(', 'def label_mounted(')
        partition = getsource(panel.partition_labels).replace('mounted(inputs,', 'label_mounted(inputs,')
        libs += [
            label_mount, partition, *(getsource(fn) for fn in (ft.terminal, compose, grade)),
            f'grade(out,{prediction_ref!r},{prediction_pin!r},{expectation!r},{labels["ref"]!r},'
            f'{labels["seal_sha256"]!r},{relayed!r})',
        ]
        slug = SLUG + '-score'
        mounts = [prediction_ref, labels['ref']] if relayed is None else [labels['ref']]
        competitions, outputs = [], [RESULT, ROWS]
    runtime = '\n\n'.join((preamble, '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *libs)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return panel.write_package(out, meta, runtime.encode(), dict(outputs=outputs, device='CPU',
                              labels_mounted=stage == 'grade', input_pins=expectation), version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--owner', choices=OWNERS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive-ref', required=True)
    parser.add_argument('--archive-pin', required=True)
    parser.add_argument('--gpu-pin', required=True)
    parser.add_argument('--bridge-mount-ref')
    parser.add_argument('--prediction-ref')
    parser.add_argument('--prediction-pin')
    parser.add_argument('--prediction-seal-file', type=Path)
    parser.add_argument('--prediction-decisions-file', type=Path)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(package(**vars(parser.parse_args()))))
