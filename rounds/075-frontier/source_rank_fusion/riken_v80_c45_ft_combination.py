"""Score frozen C45 and FT decisions together on the exact RIKEN v80 archive."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import riken_c45_terminal_witness as c45
import riken_v80_ft_terminal_transfer as ft
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-riken-v80-c45-ft-combo'
RESULT = 'riken_v80_c45_ft_combination.json'
ROWS = 'riken_v80_c45_ft_combination.csv'
ARMS = ('stock', 'c45', 'ft_terminal', 'ft_rank2', 'c45_then_ft_terminal', 'c45_then_ft_rank2')
POLICY = (
    'Replay the frozen C45 head transposition before either independently evaluated FT insertion rule. '
    'Use the sealed FT candidate and insertion target, without changing any eligibility or threshold. '
    'The primary comparison preserves the C45 leader via the FT rank-2 rule and uses C45 alone as control. '
    'The full FT comparison permits FT to overwrite a C45 leader. This is the same 80-query held-source '
    'panel used to observe both interventions, with previously scored ranks and no new model requests.'
)


def load_stage(pins):
    ref, name, pin, artifact, hash_field = pins
    path = mounted(ref.split('/')[1], name)
    seal = json.loads(payload(path, pin))
    return seal, payload(path.with_name(artifact), seal[hash_field])


def rank_slate(values, truth, identify):
    keys = [identify(smiles) for smiles in values]
    if None in keys or len(set(keys)) != len(keys) or len(keys) > 25:
        raise ValueError('Invalid normalized candidate list')
    return keys.index(truth) + 1 if truth in keys else 0


def replay(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    archive = mounted(pins['archive'].split('/')[1], STOCK)
    stock = rankings(payload(archive, pins['stock_pin']))
    c45_seal, c45_decisions = load_stage(pins['c45_blind'])
    ft_seal, ft_decisions = load_stage(pins['ft_blind'])
    c45_grade, c45_scores = load_stage(pins['c45_grade'])
    ft_grade, ft_scores = load_stage(pins['ft_grade'])
    if (len(stock) != CASES or c45_grade['stock_rank_parity'] != CASES
            or ft_grade['original_stock_rank_parity'] != CASES
            or c45_grade['prediction_seal_sha256'] != pins['c45_blind'][2]
            or ft_grade['prediction_seal_sha256'] != pins['ft_blind'][2]
            or ft_grade['prediction_seal'] != ft_seal
            or any(s['status'] != 'sealed' or not s['no_labels'] or s['competition_submission']
                   or s['new_model_requests'] or s['stock_sha256'] != pins['stock_pin']
                   or (s['cases'], s['scans']) != (CASES, SCANS) for s in (c45_seal, ft_seal))):
        raise ValueError('Frozen prediction or detached grade does not match the original stock')
    c45_decisions, ft_decisions = map(json.loads, (c45_decisions, ft_decisions))
    c45_rows, ft_rows = (list(csv.DictReader(StringIO(raw.decode()))) for raw in (c45_scores, ft_scores))
    c45_expected, ft_expected = ({r['molecule_id']: r for r in rows} for rows in (c45_rows, ft_rows))
    if (len(c45_rows) != CASES or len(ft_rows) != CASES or any(rows.keys() != stock.keys()
            for rows in (c45_expected, ft_expected, c45_decisions, ft_decisions))):
        raise ValueError('Prior blind predictions or rank rosters differ')

    identify, rows = identity_function(), []
    for mid, original in sorted(stock.items()):
        c45_case, ft_case = c45_decisions[mid], ft_decisions[mid]
        a, b = c45_expected[mid], ft_expected[mid]
        slot, target = c45_case['slot'], ft_case['target']
        n, entries = int(a['stock']), ft_case['ft']
        ft_rank = int(b['ft_only'])
        if ((a['stock'], a['scaffold']) != (b['stock'], b['scaffold'])
                or len(original) != c45_case['size'] or not 0 <= n <= len(original)
                or not 0 <= ft_rank <= len(entries) or slot != int(a['swap_slot'])
                or (slot and (c45_case['protected'] or not 2 <= slot <= min(5, len(original))))
                or target not in (0, 1, 2) or (target and (not entries or not ft_case['eligible']))):
            raise ValueError(f'Conflicting original rank, protection or action at {mid}')
        c45_slate = original.copy()
        if slot:
            c45_slate[0], c45_slate[slot - 1] = c45_slate[slot - 1], c45_slate[0]
        leader = entries[0] if entries else None
        second = 2 if target else 0
        slates = dict(stock=original, c45=c45_slate, ft_terminal=terminal(original, leader, target, identify),
                      ft_rank2=terminal(original, leader, second, identify),
                      c45_then_ft_terminal=terminal(c45_slate, leader, target, identify),
                      c45_then_ft_rank2=terminal(c45_slate, leader, second, identify))
        if (slates['ft_terminal'] != ft_case['terminal'] or slates['ft_rank2'] != ft_case['rank2_only']
                or slates['c45_then_ft_rank2'][0] != c45_slate[0]
                or any(len(values) != len(original) for values in slates.values())):
            raise ValueError(f'Frozen FT injection or protected C45 head differs at {mid}')
        stock_truth = identify(original[n - 1]) if n else None
        ft_truth = identify(entries[ft_rank - 1]['smiles']) if ft_rank else None
        truth = stock_truth or ft_truth
        if ((n and ft_rank and stock_truth != ft_truth) or (n or ft_rank) and truth is None
                or rank_slate([r['smiles'] for r in entries], truth, identify) != ft_rank):
            raise ValueError(f'Independent FT and stock truth ranks disagree at {mid}')
        ranks = {arm: rank_slate(values, truth, identify) for arm, values in slates.items()}
        if ((ranks['stock'], ranks['c45'], ranks['ft_terminal'], ranks['ft_rank2']) !=
                (n, int(a['early_only']), int(b['terminal']), int(b['rank2_only']))):
            raise ValueError(f'An independently scored standalone rank did not reproduce at {mid}')
        rows.append(dict(molecule_id=mid, scaffold=a['scaffold'], **ranks, c45_changed=bool(slot),
                         ft_changed=slates['ft_terminal'] != original,
                         ft_rank2_changed=slates['ft_rank2'] != original,
                         combined_ft_changed=slates['c45_then_ft_terminal'] != c45_slate,
                         combined_rank2_changed=slates['c45_then_ft_rank2'] != c45_slate,
                         combined_ft_changed_c45_head=slates['c45_then_ft_terminal'][0] != c45_slate[0]))

    path = out / ROWS
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    actions = {key: sum(r[key] for r in rows) for key in rows[0] if 'changed' in key}
    actions['c45_and_ft'] = sum(r['c45_changed'] and r['ft_changed'] for r in rows)
    actions['c45_and_ft_rank2'] = sum(r['c45_changed'] and r['ft_rank2_changed'] for r in rows)
    result = dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY, input_pins=pins,
                  standalone_rank_parity=CASES, new_model_requests=0, competition_submission=False,
                  actions=actions, rows_sha256=sha256(path.read_bytes()).hexdigest(),
                  metrics={arm: summary(rows, arm, 'stock') for arm in ARMS},
                  against_c45={arm: summary(rows, arm, 'c45') for arm in ARMS[-2:]})
    dump(out / RESULT, result)
    print(json.dumps(result['against_c45']), flush=True)


def build(out):
    ft_receipt = json.loads((c45.REFS / '075-riken-v80-ft-terminal-transfer-2026-11-30.json').read_bytes())
    c45_receipt = json.loads((c45.REFS / '075-riken-c45-terminal-witness-qingyu-2026-11-30.json').read_bytes())
    ft_blind, ft_grade = (ft_receipt['stages'][key] for key in ('blind', 'grade'))
    cs, fs = c45_receipt['prediction'], ft_blind['seal']
    if (ft_receipt['status'] != 'VERIFIED' or c45_receipt['status'] != 'VERIFIED'
            or cs['stock_sha256'] != fs['stock_sha256'] or cs['inputs']['ref'] != fs['config']['archive_ref']
            or cs['inputs']['seal_sha256'] != fs['config']['archive_pin']
            or cs['inputs']['archive_sha256'] != fs['config']['gpu_pin']):
        raise ValueError('Standalone evaluations must certify the same original RIKEN archive')
    pins = dict(archive=cs['inputs']['ref'], stock_pin=cs['stock_sha256'],
                c45_blind=(c45_receipt['ref'], c45.SEAL, c45_receipt['prediction_seal_sha256'],
                           c45.PREDICTIONS, 'predictions_sha256'),
                c45_grade=(c45_receipt['score_ref'], c45.RESULT, c45_receipt['result_sha256'], c45.ROWS, 'rows_sha256'),
                ft_blind=(ft_blind['ref'], ft.SEAL, ft_blind['prediction_seal_sha256'], ft.PREDICTIONS, 'predictions_sha256'),
                ft_grade=(ft_grade['ref'], ft.RESULT, ft_grade['result_sha256'], ft.ROWS, 'rows_sha256'))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    prelude = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
               'from pathlib import Path\ninputs=Path("/kaggle/input")')
    constants = {k: globals()[k] for k in ('POLICY', 'RESULT', 'ROWS', 'ARMS')}
    constants.update(CASES=c45.CASES, SCANS=c45.SCANS, STOCK=c45.STOCK)
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                          functions(HERE / 'npx_head_protection.py', ('mounted', 'payload', 'dump', 'rankings', 'summary')),
                          functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                          *(getsource(f) for f in (ft.terminal, load_stage, rank_slate, replay)),
                          f'replay(Path("/kaggle/working"),{pins!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    mounts = [pins['archive'], *(pins[key][0] for key in ('c45_blind', 'c45_grade', 'ft_blind', 'ft_grade'))]
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{SLUG}/1', mounts=mounts, pins=pins, outputs=[RESULT, ROWS],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
